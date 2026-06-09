"""
train_kws_SB.py — KWS 학습 (화자 독립 / speaker-independent split 버전).

kws/train_kws.py 의 변형. 모델·학습 루프·저장 형식은 100% 동일하고,
**데이터 분할 방식만** 다르다:

  kws/train_kws.py   : stratified_split — 클래스 균등 랜덤 (화자 섞임).
                       val/test 에 train 과 같은 화자 목소리가 들어감 → 점수 낙관적.
  본 파일 (SB)        : speaker-holdout — 한 화자를 통째로 test 로 분리.
                       test = 학습에서 한 번도 안 들은 목소리 → "새 사람에게도
                       되는가" 를 정직하게 측정 (발표용 headline 지표).

분할:
  test  = --test-speaker 화자 전체 (기본 seol).
  train/val = 나머지 화자들에서 클래스 균등(stratified) 분할 (val = pool 의 15%).
  → val 은 train 과 같은 화자 (모델 선택용), test 만 미관측 화자 (최종 평가).

분할 seed 고정 → 모든 stage/seed 가 동일 split (공정 비교 + test 누수 방지).

실행 (kws 패키지를 import 하므로 어디서 실행해도 됨 — sys.path 자동 설정):
  python3 training/train_kws_SB.py --config kws/configs/stage9_final.json
  python3 training/train_kws_SB.py --config kws/configs/stage3_batchnorm.json --test-speaker park

출력:
  weights/kws_model.pth                         (전 seed 중 best val_acc — 배포용)
  kws/ablation/results_spk_indep/<name>.json    (seed별 history + 집계 + test confusion)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

# 이 파일은 project/training/ 에 위치 → PROJECT_DIR = project/ (kws 패키지의 부모)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from kws.audio_features import (
    wav_to_logmel, load_wav, N_SAMPLES, N_MELS, N_FRAMES, SAMPLE_RATE,
)
from kws.model_kws import build_model

# ---- 경로 (kws/ 가 아니라 training/ 에 있으므로 명시적으로 kws 가리킴) ----
VOICE_DIR = os.path.join(PROJECT_DIR, "dataset", "voice")
LABELS_JSON = os.path.join(PROJECT_DIR, "kws", "configs", "labels.json")
# 랜덤-split 결과(kws/ablation/results)와 안 섞이게 별도 폴더
RESULTS_DIR = os.path.join(PROJECT_DIR, "kws", "ablation", "results_spk_indep")
DEFAULT_MODEL_OUT = os.path.join(PROJECT_DIR, "weights", "kws_model.pth")

SPLIT_SEED = 42            # 분할 seed 고정 (stage/seed 무관 동일 split)
VAL_RATIO_OF_POOL = 0.15   # train+val pool(=비-test 화자) 중 val 비율
DEFAULT_TEST_SPEAKER = "seol"


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_labels(path=LABELS_JSON):
    with open(path) as f:
        cfg = json.load(f)
    return cfg["labels"], cfg["label_to_sign"]


def speaker_of(path):
    """파일명 <speaker>_NNN.wav → 화자 식별자."""
    return os.path.basename(path).split("_")[0]


def speaker_holdout_split(paths, targets, n_classes, test_speaker,
                          seed=SPLIT_SEED, val_ratio=VAL_RATIO_OF_POOL):
    """화자 독립 분할.

      test  = test_speaker 의 모든 샘플 (학습에서 미관측).
      train/val = 나머지 화자 pool 을 클래스별 stratified 로 분할.

    분할 seed 고정 → stage/seed 무관 동일. 각 클래스가 train/val 모두에 등장.
    """
    rng = random.Random(seed)
    test_idx, pool = [], []
    for i, p in enumerate(paths):
        (test_idx if speaker_of(p) == test_speaker else pool).append(i)

    by_class = {c: [] for c in range(n_classes)}
    for i in pool:
        by_class[targets[i]].append(i)

    train_idx, val_idx = [], []
    for c, idxs in by_class.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n_va = int(round(len(idxs) * val_ratio))
        val_idx += idxs[:n_va]
        train_idx += idxs[n_va:]
    return train_idx, val_idx, test_idx


# ===== Dataset (kws/train_kws.py 와 동일) =====
class KWSDataset(Dataset):
    """dataset/voice/<label>/*.wav → (log-mel, label_idx).

    파형을 메모리에 캐시하고 __getitem__ 에서 log-mel 계산
    (augment 시 파형 단계 변형이 필요하므로 raw 캐시가 유연).
    """

    def __init__(self, voice_dir, labels, augment=False, bg_label="background"):
        self.labels = labels
        self.augment = augment
        self.bg_idx = labels.index(bg_label) if bg_label in labels else -1

        self.waveforms = []
        self.targets = []
        self.paths = []
        for idx, label in enumerate(labels):
            for wav in sorted(glob.glob(os.path.join(voice_dir, label, "*.wav"))):
                w = load_wav(wav)
                w = self._fix_len(w)
                self.waveforms.append(w)
                self.targets.append(idx)
                self.paths.append(wav)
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
        shift = random.randint(-int(0.1 * SAMPLE_RATE), int(0.1 * SAMPLE_RATE))
        w = np.roll(w, shift)
        if random.random() < 0.5:
            w = w + np.random.randn(len(w)).astype(np.float32) * random.uniform(0.002, 0.01)
        if self._bg_pool and random.random() < 0.3:
            bg = random.choice(self._bg_pool)
            w = w + bg * random.uniform(0.1, 0.4)
        return np.clip(w, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _spec_augment(mel):
        m = mel.clone()
        f = random.randint(0, 8)
        f0 = random.randint(0, max(0, N_MELS - f))
        m[:, f0:f0 + f, :] = 0
        t = random.randint(0, 20)
        t0 = random.randint(0, max(0, N_FRAMES - t))
        m[:, :, t0:t0 + t] = 0
        return m

    def __getitem__(self, i):
        w = self.waveforms[i]
        if self.augment:
            w = self._augment_wave(w)
        mel = wav_to_logmel(w)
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
        # val(같은 화자) 기준 best 모델 선택 — test(미관측 화자) 는 절대 안 봄
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ---- 선택된 best 모델을 미관측 화자 test set 에서 1회 최종 평가 ----
    model.load_state_dict(best_state)
    _, test_acc, test_pc, test_conf = evaluate(model, test_loader, device, n_classes)
    test_eval = {"test_acc": test_acc, "per_class_acc": test_pc, "confusion": test_conf}
    dt = time.time() - t0
    print(f"  seed {seed}: val_acc={best_acc:.3f}  test_acc(미관측화자)={test_acc:.3f}  "
          f"({epochs}ep, {dt:.0f}s)", flush=True)
    return hist, best_acc, test_acc, best_state, test_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="stageN.json 경로")
    ap.add_argument("--voice-dir", default=VOICE_DIR)
    ap.add_argument("--test-speaker", default=DEFAULT_TEST_SPEAKER,
                    help=f"test 로 분리할 화자 (기본 {DEFAULT_TEST_SPEAKER}). "
                         "이 화자는 학습에서 완전히 제외됨.")
    ap.add_argument("--model-out", default=DEFAULT_MODEL_OUT,
                    help="best 모델 저장 경로 (배포용)")
    ap.add_argument("--result-out", default=None,
                    help="ablation 결과 JSON (기본 kws/ablation/results_spk_indep/<name>.json)")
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

    # ---- 데이터셋: train 은 augment 가변, eval(val/test) 은 항상 clean ----
    full_train = KWSDataset(args.voice_dir, labels, augment=bool(cfg.get("augment", False)))
    full_eval = KWSDataset(args.voice_dir, labels, augment=False)
    n = len(full_train)
    if n == 0:
        print(f"[error] {args.voice_dir} 에 wav 가 없음. record_voice.py 로 수집 필요.")
        return

    speakers = sorted({speaker_of(p) for p in full_eval.paths})
    if args.test_speaker not in speakers:
        print(f"[error] test-speaker '{args.test_speaker}' 없음. 가용 화자: {speakers}")
        return
    print(f"  samples={n}  speakers={speakers}  "
          f"class_counts={dict(zip(labels, full_train.class_counts()))}")

    # ---- 화자 독립 분할 (seed 고정 → 모든 stage 동일) ----
    train_idx, val_idx, test_idx = speaker_holdout_split(
        full_eval.paths, full_eval.targets, n_classes, args.test_speaker)
    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(full_eval, val_idx)
    test_ds = Subset(full_eval, test_idx)
    train_spk = sorted({speaker_of(full_eval.paths[i]) for i in train_idx})
    print(f"  [화자독립] test화자='{args.test_speaker}' | train/val화자={train_spk}")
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
        if val_acc > best_val_overall:
            best_val_overall, best_state, best_test_eval = val_acc, state, test_ev

    val_mean, val_std = float(np.mean(val_accs)), float(np.std(val_accs))
    test_mean, test_std = float(np.mean(test_accs)), float(np.std(test_accs))
    print(f"[{name}] val_acc = {val_mean:.3f} ± {val_std:.3f}  | "
          f"test_acc(미관측화자 {args.test_speaker}) = {test_mean:.3f} ± {test_std:.3f}  "
          f"(seeds {seeds})")

    # ---- 배포 모델 저장 (val 기준 best seed). 형식은 voice_detector 호환 ----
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
        "split_method": "speaker_independent",
        "test_speaker": args.test_speaker,
        "train_val_speakers": train_spk,
        "split": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        # headline = test (미관측 화자, 편향 없는 일반화 지표). val 은 모델 선택용.
        "test_acc_mean": test_mean, "test_acc_std": test_std, "test_acc_per_seed": test_accs,
        "val_acc_mean": val_mean, "val_acc_std": val_std, "val_acc_per_seed": val_accs,
        "best_eval": best_test_eval,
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
