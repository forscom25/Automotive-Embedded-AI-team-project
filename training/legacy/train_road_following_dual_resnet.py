"""
Dual-input road following 학습 — ResNet18 backbone.

팀원의 AlexNet 학습(train_road_following_dual.py)과의 공정 비교를 위해
하이퍼파라미터/데이터 split/augmentation 은 동일하게 유지하고 백본만 교체.

입력 annotation 파일:
  - dataset/annotations/annotation_dual_*.txt  (모든 세션 자동 로드)

출력:
  - project/road_following_dual_resnet18_model.pth
  - project/road_following_dual_resnet18_history.json

실행:
  $ python3 project/train_road_following_dual_resnet.py
"""

import glob
import json
import os
import random
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from models.legacy.dual_road_model_resnet import (
    MultiDualCenterDataset, DualResNet18Regressor,
    TRAIN_TRANSFORMS, TEST_TRANSFORMS,
)


# ---- 경로 ----
ANNOT_DIR = os.path.join(PROJECT_DIR, "dataset", "annotations")
# dataset/annotations/annotation_dual_*.txt 전체 자동 로드 (세션·tag 무관)
ANNOT_PATHS = sorted(glob.glob(os.path.join(ANNOT_DIR, "annotation_dual_*.txt")))
IMAGE_DIR = os.path.join(PROJECT_DIR, "dataset", "images")
MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_dual_resnet18_model.pth")
HISTORY_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_dual_resnet18_history.json")

# ---- 하이퍼파라미터 (AlexNet 학습과 동일 — 공정 비교) ----
BATCH_SIZE = 16
NUM_EPOCHS = 60
LR = 1e-4
WEIGHT_DECAY = 1e-5
TRAIN_RATIO = 0.85
SEED = 42
NUM_WORKERS = 2
PIN_MEMORY = True
PRETRAINED = True
FREEZE_BACKBONE = False   # head-only. False 면 end-to-end fine-tune.

# 평가지표 디노멀라이즈용 (640x360 영상 기준)
ORIG_W = 640
ORIG_H = 360


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized_to_pixel_error(pred, target):
    """pred, target: (N, 4) normalized [-1, +1].
    원본 픽셀 단위 평균 절대오차로 변환해 (x_avg, y_avg) 반환."""
    diff = (pred - target).abs()
    px = (diff[:, [0, 2]] * 0.5 * ORIG_W).mean().item()
    py = (diff[:, [1, 3]] * 0.5 * ORIG_H).mean().item()
    return px, py


def main():
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ---- 데이터셋 ----
    full_train = MultiDualCenterDataset(
        ANNOT_PATHS, IMAGE_DIR,
        transform=TRAIN_TRANSFORMS, random_flip=True,
    )
    full_eval = MultiDualCenterDataset(
        ANNOT_PATHS, IMAGE_DIR,
        transform=TEST_TRANSFORMS, random_flip=False,
    )
    n = len(full_train)
    n_train = int(n * TRAIN_RATIO)
    n_val = n - n_train
    print("annotation 별 라벨 수:")
    for fn, cnt in full_train.source_counts.items():
        print(f"  {fn}: {cnt}")
    print(f"samples total={n}, train={n_train}, val={n_val}")

    gen = torch.Generator().manual_seed(SEED)
    train_indices, val_indices = random_split(range(n), [n_train, n_val], generator=gen)
    train_indices, val_indices = list(train_indices), list(val_indices)

    train_ds = torch.utils.data.Subset(full_train, train_indices)
    val_ds = torch.utils.data.Subset(full_eval, val_indices)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )

    # ---- 모델 ----
    model = DualResNet18Regressor(
        pretrained=PRETRAINED, freeze_backbone=FREEZE_BACKBONE,
    ).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: DualResNet18Regressor  "
          f"params total {n_total/1e6:.1f}M  trainable {n_train_p/1e3:.1f}K  "
          f"(freeze_backbone={FREEZE_BACKBONE})")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS,
    )

    # ---- 학습 루프 ----
    history = {"train_loss": [], "val_loss": [], "val_err_px_x": [], "val_err_px_y": []}
    best_val = float("inf")
    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        n_seen = 0
        for cam0, cam1, label in train_loader:
            cam0 = cam0.to(device, non_blocking=True)
            cam1 = cam1.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            pred = model(cam0, cam1)
            loss = criterion(pred, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = cam0.size(0)
            train_loss_sum += loss.item() * bs
            n_seen += bs
        train_loss = train_loss_sum / max(n_seen, 1)

        # ---- val ----
        model.eval()
        val_loss_sum = 0.0
        err_x_sum = 0.0
        err_y_sum = 0.0
        n_v = 0
        with torch.no_grad():
            for cam0, cam1, label in val_loader:
                cam0 = cam0.to(device, non_blocking=True)
                cam1 = cam1.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                pred = model(cam0, cam1)
                loss = criterion(pred, label)
                bs = cam0.size(0)
                val_loss_sum += loss.item() * bs
                ex, ey = normalized_to_pixel_error(pred, label)
                err_x_sum += ex * bs
                err_y_sum += ey * bs
                n_v += bs
        val_loss = val_loss_sum / max(n_v, 1)
        err_x = err_x_sum / max(n_v, 1)
        err_y = err_y_sum / max(n_v, 1)

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_err_px_x"].append(err_x)
        history["val_err_px_y"].append(err_y)

        elapsed = time.time() - t0
        flag = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            flag = " *best"

        print(
            f"epoch {epoch:3d}/{NUM_EPOCHS}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"val_err_px=({err_x:5.1f}, {err_y:5.1f})  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"t={elapsed:5.0f}s{flag}"
        )

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    print()
    print("=" * 60)
    print(f"학습 종료. best val loss = {best_val:.4f}")
    print(f"모델: {MODEL_PATH}")
    print(f"학습 히스토리: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
