"""
train_kws.py — KWS 학습 master (config 구동, ablation stage 1개 실행).

패턴은 training/train_path_dual_resnet.py 모방:
  - seed 고정, random_split 85:15, Adam/CosineAnnealing, history JSON tmp→replace 저장.
변경점:
  - 입력 이미지 → log-mel(audio_features), 출력 5점 회귀 → 7클래스 softmax,
  - loss masked_smooth_l1 → CrossEntropyLoss,
  - metric err_px → accuracy + per-class acc + confusion matrix.

ablation 의 한 stage 를 JSON config 로 제어:
  python3 -m kws.train_kws --config kws/configs/stage0_baseline.json

config 키:
  stage, name, optimizer(sgd|adam), lr, momentum, weight_decay,
  batch_norm, dropout, lr_schedule(constant|cosine), augment(bool),
  arch(plain|dscnn), seeds[list], epochs, batch_size

출력:
  weights/kws_model.pth                     (전 seed 중 best val_acc 모델 — 배포용)
  kws/ablation/results/<name>.json          (seed별 history + 집계 + confusion)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from kws.audio_features import (
    wav_to_logmel, load_wav, N_SAMPLES, N_MELS, N_FRAMES, SAMPLE_RATE,
)
from kws.model_kws import build_model

# ---- 경로 ----
VOICE_DIR = os.path.join(PROJECT_DIR, "dataset", "voice")
LABELS_JSON = os.path.join(SCRIPT_DIR, "configs", "labels.json")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "ablation", "results")
DEFAULT_MODEL_OUT = os.path.join(PROJECT_DIR, "weights", "kws_model.pth")

SPLIT_SEED = 42          # 데이터 split 은 stage/seed 무관 고정 (공정 비교)
# train/val/test 3분할. val = 학습 중 best 모델 선택, test = 최종 편향없는 평가.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (나머지)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_labels(path=LABELS_JSON):
    with open(path) as f:
        cfg = json.load(f)
    return cfg["labels"], cfg["label_to_sign"]


def stratified_split(targets, n_classes, seed=SPLIT_SEED,
                     train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO):
    """클래스별로 균등하게 train/val/test 분할 (각 클래스가 세 set 모두에 등장).

    분할은 seed 고정 → stage/seed 무관하게 항상 동일 (공정 비교 + test 누수 방지).
    """
    rng = random.Random(seed)
    by_class = {c: [] for c in range(n_classes)}
    for idx, t in enumerate(targets):
        by_class[t].append(idx)
    train_idx, val_idx, test_idx = [], [], []
    for c, idxs in by_class.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        train_idx += idxs[:n_tr]
        val_idx += idxs[n_tr:n_tr + n_va]
        test_idx += idxs[n_tr + n_va:]
    return train_idx, val_idx, test_idx


# ===== Dataset =====
class KWSDataset(Dataset):
    """dataset/voice/<label>/*.wav → (log-mel, label_idx).

    파형을 메모리에 캐시하고 __getitem__ 에서 log-mel 계산
    (augment 시 파형 단계 변형이 필요하므로 raw 캐시가 유연).
    """

    def __init__(self, voice_dir, labels, augment=False, bg_label="background"):
        self.labels = labels
        self.augment = augment
        self.bg_idx = labels.index(bg_label) if bg_label in labels else -1

        self.waveforms = []     # list[np.ndarray(N_SAMPLES)]
        self.targets = []       # list[int]
        self.paths = []
        for idx, label in enumerate(labels):
            for wav in sorted(glob.glob(os.path.join(voice_dir, label, "*.wav"))):
                w = load_wav(wav)
                w = self._fix_len(w)
                self.waveforms.append(w)
                self.targets.append(idx)
                self.paths.append(wav)
        # background 파형 풀 (noise mixup augmentation 용)
        self._bg_pool = [self.waveforms[i] for i, t in enumerate(self.targets)
                         if t == self.bg_idx]

    @staticmethod
    def _fix_len(w):
        if len(w) >= N_SAMPLES:
            return w[:N_SAMPLES]
        return np.pad(w, (0, N_SAMPLES - len(w)))

    def __len__(self):
        return len(self.targets)

    def class_counts(self):
        c = [0] * len(self.labels)
        for t in self.targets:
            c[t] += 1
        return c

    def _augment_wave(self, w):
        # time shift ±100ms
        shift = random.randint(-int(0.1 * SAMPLE_RATE), int(0.1 * SAMPLE_RATE))
        w = np.roll(w, shift)
        # gaussian noise
        if random.random() < 0.5:
            w = w + np.random.randn(len(w)).astype(np.float32) * random.uniform(0.002, 0.01)
        # background mixup (실제 잡음에 강건)
        if self._bg_pool and random.random() < 0.3:
            bg = random.choice(self._bg_pool)
            w = w + bg * random.uniform(0.1, 0.4)
        return np.clip(w, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _spec_augment(mel):
        # mel: (1, N_MELS, N_FRAMES). time/freq mask.
        m = mel.clone()
        # freq mask
        f = random.randint(0, 8)
        f0 = random.randint(0, max(0, N_MELS - f))
        m[:, f0:f0 + f, :] = 0
        # time mask
        t = random.randint(0, 20)
        t0 = random.randint(0, max(0, N_FRAMES - t))
        m[:, :, t0:t0 + t] = 0
        return m

    def __getitem__(self, i):
        w = self.waveforms[i]
        if self.augment:
            w = self._augment_wave(w)
        mel = wav_to_logmel(w)                  # (1, N_MELS, N_FRAMES)
        if self.augment and random.random() < 0.5:
            mel = self._spec_augment(mel)
        return mel, self.targets[i]


def make_optimizer(model, cfg):
    name = cfg.get("optimizer", "adam").lower()
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr,
                               momentum=float(cfg.get("momentum", 0.0)),
                               weight_decay=wd)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)


def make_scheduler(optimizer, cfg, epochs):
    if cfg.get("lr_schedule", "constant").lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return None


def evaluate(model, loader, device, n_classes):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    loss_sum, n = 0.0, 0
    conf = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.no_grad():
        for mel, y in loader:
            mel = mel.to(device); y = y.to(device)
            logits = model(mel)
            loss_sum += loss_fn(logits, y).item() * mel.size(0)
            n += mel.size(0)
            pred = logits.argmax(1)
            for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf[t, p] += 1
    acc = float(np.trace(conf)) / max(conf.sum(), 1)
    per_class = [float(conf[c, c]) / max(conf[c].sum(), 1) for c in range(n_classes)]
    return loss_sum / max(n, 1), acc, per_class, conf.tolist()


def train_one_seed(cfg, seed, train_ds, val_ds, test_ds, device, n_classes):
    seed_all(seed)
    bs = int(cfg.get("batch_size", 32))
    epochs = int(cfg.get("epochs", 50))
    nw = int(cfg.get("num_workers", 2))

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=nw, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)

    model = build_model(cfg, n_classes=n_classes).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg, epochs)
    loss_fn = nn.CrossEntropyLoss()

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        run, n = 0.0, 0
        for mel, y in train_loader:
            mel = mel.to(device); y = y.to(device)
            logits = model(mel)
            loss = loss_fn(logits, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            run += loss.item() * mel.size(0); n += mel.size(0)
        if scheduler:
            scheduler.step()
        train_loss = run / max(n, 1)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, n_classes)
        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        # val 기준으로 best 모델 선택 (test 는 절대 보지 않음 → 누수 방지)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ---- 선택된 best 모델을 test set 에서 1회 최종 평가 ----
    model.load_state_dict(best_state)
    _, test_acc, test_pc, test_conf = evaluate(model, test_loader, device, n_classes)
    test_eval = {"test_acc": test_acc, "per_class_acc": test_pc, "confusion": test_conf}
    dt = time.time() - t0
    print(f"  seed {seed}: val_acc={best_acc:.3f}  test_acc={test_acc:.3f}  "
          f"({epochs}ep, {dt:.0f}s)", flush=True)
    return hist, best_acc, test_acc, best_state, test_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="stageN.json 경로")
    ap.add_argument("--voice-dir", default=VOICE_DIR)
    ap.add_argument("--model-out", default=DEFAULT_MODEL_OUT,
                    help="best 모델 저장 경로 (배포용)")
    ap.add_argument("--result-out", default=None,
                    help="ablation 결과 JSON (기본 kws/ablation/results/<name>.json)")
    ap.add_argument("--epochs", type=int, default=None, help="config epochs override")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    name = cfg.get("name", os.path.splitext(os.path.basename(args.config))[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels, _ = load_labels()
    n_classes = len(labels)
    print(f"[{name}] device={device}  classes={labels}")

    # ---- 데이터셋: train 은 augment 가변, val 은 항상 clean ----
    full_train = KWSDataset(args.voice_dir, labels, augment=bool(cfg.get("augment", False)))
    full_eval = KWSDataset(args.voice_dir, labels, augment=False)
    n = len(full_train)
    if n == 0:
        print(f"[error] {args.voice_dir} 에 wav 가 없음. record_voice.py 로 수집 필요.")
        return
    print(f"  samples={n}  class_counts={dict(zip(labels, full_train.class_counts()))}")

    # 클래스별 균등 train/val/test 분할 (seed 고정 → 모든 stage 동일)
    train_idx, val_idx, test_idx = stratified_split(full_eval.targets, n_classes)
    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(full_eval, val_idx)
    test_ds = Subset(full_eval, test_idx)
    print(f"  train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}  "
          f"(arch={cfg.get('arch','plain')} opt={cfg.get('optimizer','adam')} "
          f"bn={cfg.get('batch_norm',False)} aug={cfg.get('augment',False)})")

    seeds = cfg.get("seeds", [42])
    per_seed_hist, val_accs, test_accs = [], [], []
    best_val_overall, best_state, best_test_eval = -1.0, None, None
    for s in seeds:
        hist, val_acc, test_acc, state, test_ev = train_one_seed(
            cfg, s, train_ds, val_ds, test_ds, device, n_classes)
        per_seed_hist.append(hist); val_accs.append(val_acc); test_accs.append(test_acc)
        # 배포 모델은 val 기준 best seed (test 누수 방지)
        if val_acc > best_val_overall:
            best_val_overall, best_state, best_test_eval = val_acc, state, test_ev

    val_mean, val_std = float(np.mean(val_accs)), float(np.std(val_accs))
    test_mean, test_std = float(np.mean(test_accs)), float(np.std(test_accs))
    print(f"[{name}] val_acc = {val_mean:.3f} ± {val_std:.3f}  | "
          f"test_acc = {test_mean:.3f} ± {test_std:.3f}  (seeds {seeds})")

    # ---- 배포 모델 저장 (val 기준 best seed) ----
    if best_state is not None:
        os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
        torch.save({"state_dict": best_state, "cfg": cfg, "labels": labels},
                   args.model_out)
        print(f"  best 모델 저장 → {args.model_out}")

    # ---- ablation 결과 저장 ----
    result_out = args.result_out or os.path.join(RESULTS_DIR, f"{name}.json")
    os.makedirs(os.path.dirname(result_out), exist_ok=True)
    result = {
        "name": name, "stage": cfg.get("stage"), "config": cfg,
        "labels": labels, "seeds": seeds,
        "split": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        # headline = test (편향 없는 최종 지표). val 은 모델 선택용.
        "test_acc_mean": test_mean, "test_acc_std": test_std, "test_acc_per_seed": test_accs,
        "val_acc_mean": val_mean, "val_acc_std": val_std, "val_acc_per_seed": val_accs,
        "best_eval": best_test_eval,   # test set 기준 per-class + confusion
        "history_per_seed": per_seed_hist,
        "n_params": sum(p.numel() for p in build_model(cfg, n_classes).parameters()),
    }
    tmp = result_out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, result_out)
    print(f"  ablation 결과 저장 → {result_out}")


if __name__ == "__main__":
    main()
