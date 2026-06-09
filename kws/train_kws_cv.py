"""
train_kws_cv.py — K-fold cross-validation 버전 (개인 실험용).

⚠️ 팀 공용 파일은 `train_kws.py`. 본 파일은 개인 실험 — 별도 결과 폴더에 저장.

기존 train_kws.py 차이점:
  - 기존: train/val/test (70/15/15) + N seeds (각 seed 같은 split, 다른 init)
  - 본:   train/val/test 의 trainval 부분에 K-fold CV (기본 K=5)
          - 데이터 적은 환경 (350샘플) 에서 더 robust 한 평가
          - K개 fold 각각: train (~K-1/K) / val (~1/K)
          - test 는 모든 fold 에서 동일하게 hold-out (1회만 평가)
          - Stage 비교: K개 fold val_acc 의 mean ± std
          - 배포 모델: val 기준 best fold 모델

config 키 (train_kws.py 와 동일 + 추가):
  stage, name, optimizer, lr, momentum, weight_decay, batch_norm, dropout,
  lr_schedule, augment, arch, epochs, batch_size
  + cv_folds (옵션, 기본 5) — K-fold 분할 수
  - seeds 필드는 무시 (K-fold 가 분산 측정 대체)

출력:
  weights/kws_legacy_cv_final.pth                     (val 기준 best fold 모델)
  kws/ablation/results_cv/<name>.json          (fold별 history + 집계 + test)

사용:
  python3 -m kws.train_kws_cv --config kws/configs/stage0_baseline.json
  python3 -m kws.train_kws_cv --config kws/configs/stage9_final.json --cv-folds 5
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
from torch.utils.data import DataLoader, Subset

# 기존 train_kws.py 의 함수/클래스 재사용 (중복 방지)
from kws.train_kws import (
    SPLIT_SEED, KWSDataset, seed_all, load_labels,
    make_optimizer, make_scheduler, evaluate,
)
from kws.audio_features import wav_to_logmel
from kws.model_kws import build_model


# ---- 경로 (본인 실험용 — 팀 공용과 분리) ----
VOICE_DIR = os.path.join(PROJECT_DIR, "dataset", "voice")
RESULTS_DIR_CV = os.path.join(SCRIPT_DIR, "ablation", "results_cv")
DEFAULT_MODEL_OUT_CV = os.path.join(PROJECT_DIR, "weights", "kws_legacy_cv_final.pth")

# K-fold 설정
DEFAULT_K = 5
TEST_RATIO = 0.15        # 모든 fold 에서 동일하게 hold-out


# ============================================================
# Stratified K-fold + held-out test split
# ============================================================

def stratified_kfold_with_test(targets, n_classes, k=DEFAULT_K,
                               test_ratio=TEST_RATIO, seed=SPLIT_SEED):
    """클래스별 균등 분할.

    1) 각 클래스에서 test_ratio 만큼 test 로 hold-out (seed 고정).
    2) 나머지를 K개 fold 로 stratified 분할.
       fold_i 의 val = chunk[i], train = 나머지 K-1 chunk.

    Returns:
        test_idx   : test sample indices (모든 fold 공통)
        folds      : list of (train_idx, val_idx) — K개
    """
    rng = random.Random(seed)
    by_class = {c: [] for c in range(n_classes)}
    for idx, t in enumerate(targets):
        by_class[t].append(idx)

    test_idx = []
    trainval_per_class = {}
    for c, idxs in by_class.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = int(round(n * test_ratio))
        test_idx += idxs[:n_test]
        trainval_per_class[c] = idxs[n_test:]

    # K-fold split per class, then merge across classes
    folds = [([], []) for _ in range(k)]
    for c, idxs in trainval_per_class.items():
        m = len(idxs)
        # K equal-ish chunks
        chunk_starts = [int(round(i * m / k)) for i in range(k + 1)]
        chunks = [idxs[chunk_starts[i]:chunk_starts[i + 1]] for i in range(k)]
        for fold_i in range(k):
            val_chunk = chunks[fold_i]
            train_chunk = []
            for j in range(k):
                if j != fold_i:
                    train_chunk += chunks[j]
            folds[fold_i][0].extend(train_chunk)
            folds[fold_i][1].extend(val_chunk)

    return test_idx, folds


# ============================================================
# Per-fold 학습 (train_kws.py 의 train_one_seed 와 유사)
# ============================================================

def train_one_fold(cfg, fold_i, train_ds, val_ds, device, n_classes):
    """1 fold 학습 → (history, best_val_acc, best_state)."""
    seed_all(SPLIT_SEED + fold_i)   # fold 별 다른 init seed
    model = build_model(cfg, n_classes).to(device)
    epochs = int(cfg.get("epochs", 50))
    batch_size = int(cfg.get("batch_size", 32))
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg, epochs)
    loss_fn = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=2)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        run, n = 0.0, 0
        for mel, y in train_loader:
            mel = mel.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(mel)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            run += loss.item() * mel.size(0)
            n += mel.size(0)
        if scheduler:
            scheduler.step()
        train_loss = run / max(n, 1)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, n_classes)
        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    dt = time.time() - t0
    print(f"  fold {fold_i}: val_acc={best_acc:.3f}  ({epochs}ep, {dt:.0f}s)",
          flush=True)
    return hist, best_acc, best_state


# ============================================================
# 메인 — K-fold ablation 한 stage
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="stageN.json 경로")
    ap.add_argument("--voice-dir", default=VOICE_DIR)
    ap.add_argument("--model-out", default=DEFAULT_MODEL_OUT_CV,
                    help="val 기준 best fold 모델 저장 경로")
    ap.add_argument("--result-out", default=None,
                    help="결과 JSON (기본 kws/ablation/results_cv/<name>.json)")
    ap.add_argument("--cv-folds", type=int, default=None,
                    help=f"K-fold 분할 수 (기본 {DEFAULT_K}, config 의 cv_folds 가 있으면 그거 우선)")
    ap.add_argument("--epochs", type=int, default=None, help="config epochs override")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    k_folds = args.cv_folds or int(cfg.get("cv_folds", DEFAULT_K))
    name = cfg.get("name", os.path.splitext(os.path.basename(args.config))[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels, _ = load_labels()
    n_classes = len(labels)
    print(f"[{name} CV] device={device}  classes={labels}  K={k_folds}")

    # 데이터셋 (augment 는 train 만, val/test 는 clean)
    full_train = KWSDataset(args.voice_dir, labels, augment=bool(cfg.get("augment", False)))
    full_eval = KWSDataset(args.voice_dir, labels, augment=False)
    n = len(full_train)
    if n == 0:
        print(f"[error] {args.voice_dir} 에 wav 없음.")
        return
    print(f"  samples={n}  class_counts={dict(zip(labels, full_train.class_counts()))}")

    # ---- Stratified K-fold + held-out test ----
    test_idx, folds = stratified_kfold_with_test(
        full_eval.targets, n_classes, k=k_folds, test_ratio=TEST_RATIO,
    )
    test_ds = Subset(full_eval, test_idx)
    print(f"  test (held-out) = {len(test_ds)}")
    print(f"  K-fold CV on trainval ({n - len(test_idx)}) — "
          f"fold val sizes: {[len(f[1]) for f in folds]}")
    print(f"  (arch={cfg.get('arch','plain')} opt={cfg.get('optimizer','adam')} "
          f"bn={cfg.get('batch_norm',False)} aug={cfg.get('augment',False)})")

    # ---- fold 별 학습 ----
    fold_results = []
    best_val, best_state, best_fold = -1.0, None, -1
    for fold_i, (tr_idx, va_idx) in enumerate(folds):
        train_ds = Subset(full_train, tr_idx)
        val_ds = Subset(full_eval, va_idx)
        hist, val_acc, state = train_one_fold(
            cfg, fold_i, train_ds, val_ds, device, n_classes)
        fold_results.append({
            "fold": fold_i, "train_n": len(train_ds), "val_n": len(val_ds),
            "val_acc": val_acc, "history": hist,
        })
        if val_acc > best_val:
            best_val, best_state, best_fold = val_acc, state, fold_i

    # CV 집계 (Stage 비교에 쓸 metric)
    val_accs = [r["val_acc"] for r in fold_results]
    cv_mean, cv_std = float(np.mean(val_accs)), float(np.std(val_accs))
    print(f"[{name} CV] val_acc = {cv_mean:.3f} ± {cv_std:.3f}  (K={k_folds} folds)")

    # ---- best fold 모델로 test set 1회 평가 (편향 없음) ----
    model = build_model(cfg, n_classes).to(device)
    model.load_state_dict(best_state)
    test_loader = DataLoader(test_ds, batch_size=int(cfg.get("batch_size", 32)),
                             shuffle=False, num_workers=2)
    _, test_acc, test_pc, test_conf = evaluate(model, test_loader, device, n_classes)
    print(f"[{name} CV] test_acc = {test_acc:.3f}  (best fold {best_fold} state)")

    # ---- 배포 모델 저장 (val 기준 best fold) ----
    if best_state is not None:
        os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
        torch.save({"state_dict": best_state, "cfg": cfg, "labels": labels,
                    "best_fold": best_fold, "cv_mean": cv_mean, "cv_std": cv_std,
                    "test_acc": test_acc}, args.model_out)
        print(f"  best fold 모델 저장 → {args.model_out}")

    # ---- 결과 JSON 저장 ----
    result_out = args.result_out or os.path.join(RESULTS_DIR_CV, f"{name}.json")
    os.makedirs(os.path.dirname(result_out), exist_ok=True)
    result = {
        "name": name, "stage": cfg.get("stage"), "config": cfg,
        "labels": labels, "k_folds": k_folds, "test_ratio": TEST_RATIO,
        "split": {"test": len(test_ds), "trainval_total": n - len(test_ds)},
        # headline metrics
        "cv_val_acc_mean": cv_mean, "cv_val_acc_std": cv_std,
        "cv_val_acc_per_fold": val_accs,
        "best_fold": best_fold,
        "test_acc": test_acc,                # best fold state 로 test 1회
        "test_per_class_acc": test_pc,
        "test_confusion": test_conf,
        "fold_results": fold_results,        # fold별 train/val 크기 + history
        "n_params": sum(p.numel() for p in build_model(cfg, n_classes).parameters()),
    }
    tmp = result_out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, result_out)
    print(f"  결과 저장 → {result_out}")


if __name__ == "__main__":
    main()
