"""학습된 path model 의 val_loss / err_px / intent_sensitivity 평가.

train script 와 동일 seed (42) + TRAIN_RATIO (0.85) 로 동일한 val split 재현 →
history.json 에 기록되는 epoch 별 metric 과 동일 기준으로 비교 가능.

사용:
  $ python3 debug/eval_path_model.py weights/rover_model_trained_0522_roundabout.pth
  $ python3 debug/eval_path_model.py path/to/another.pth
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

from models.dual_road_path_model import (
    MultiDualPathDataset, DualResNet18PathRegressor,
    TEST_TRANSFORMS, masked_smooth_l1_loss,
    INTENTS, ORIG_W,
)


SEED = 42
TRAIN_RATIO = 0.85
BATCH_SIZE = 16

ANNOT_DIR = os.path.join(PROJECT_DIR, "dataset", "annotations")
IMAGE_DIRS_BY_TAG = {
    "":   os.path.join(PROJECT_DIR, "dataset", "images_main"),
    "DG": os.path.join(PROJECT_DIR, "dataset", "images_DG"),
    "SB": os.path.join(PROJECT_DIR, "dataset", "images_SB"),
}


def per_guide_pixel_err(abs_px, mask):
    n_guides = abs_px.shape[1] // 2
    out = []
    for g in range(n_guides):
        m0 = mask[:, g]
        m1 = mask[:, n_guides + g]
        vals = []
        if m0.any(): vals.append(abs_px[:, g][m0])
        if m1.any(): vals.append(abs_px[:, n_guides + g][m1])
        if vals:
            out.append(float(torch.cat(vals).mean()))
        else:
            out.append(float("nan"))
    return out


def intent_sensitivity(model, loader, device, max_batches=4):
    diffs = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            cam0, cam1, _intent, _target, _mask = batch
            cam0 = cam0.to(device); cam1 = cam1.to(device)
            B = cam0.size(0)
            iL = torch.zeros(B, dtype=torch.long, device=device)
            iR = torch.full((B,), 2, dtype=torch.long, device=device)
            out_L = model(cam0, cam1, iL)
            out_R = model(cam0, cam1, iR)
            diffs.append((out_L - out_R).abs().mean().item())
    return float(np.mean(diffs)) if diffs else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", help="평가할 .pth 모델 경로")
    parser.add_argument("--cpu", action="store_true", help="CPU 강제 (GPU 점유 시)")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"[error] 모델 파일 없음: {args.model_path}")
        sys.exit(1)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device: {device}")
    print(f"model:  {args.model_path}")

    # train script 와 동일한 split 재현
    torch.manual_seed(SEED); np.random.seed(SEED)

    full_eval = MultiDualPathDataset(
        IMAGE_DIRS_BY_TAG, ANNOT_DIR,
        transform=TEST_TRANSFORMS, random_flip=False,
    )
    n = len(full_eval)
    n_train = int(n * TRAIN_RATIO)
    gen = torch.Generator().manual_seed(SEED)
    _, val_idx = random_split(range(n), [n_train, n - n_train], generator=gen)
    val_ds = Subset(full_eval, list(val_idx))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=False)

    print(f"전체 샘플: {n}, val 샘플: {len(val_ds)}")
    print(f"intent 분포 (전체): {full_eval.intent_counts}")

    model = DualResNet18PathRegressor().to(device)
    sd = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(sd)
    model.eval()

    val_loss_sum, n_v = 0.0, 0
    all_abs_px, all_mask = [], []
    with torch.no_grad():
        for cam0, cam1, intent, target, mask in val_loader:
            cam0 = cam0.to(device); cam1 = cam1.to(device)
            intent = intent.to(device); target = target.to(device); mask = mask.to(device)
            pred = model(cam0, cam1, intent)
            loss = masked_smooth_l1_loss(pred, target, mask)
            bs = cam0.size(0)
            val_loss_sum += loss.item() * bs
            n_v += bs
            abs_px = (pred - target).abs() * 0.5 * ORIG_W
            all_abs_px.append(abs_px.cpu()); all_mask.append(mask.cpu())

    val_loss = val_loss_sum / max(n_v, 1)
    all_abs_px = torch.cat(all_abs_px); all_mask = torch.cat(all_mask)
    guide_err = per_guide_pixel_err(all_abs_px, all_mask)
    overall_err_px = float(np.mean(guide_err))
    sens = intent_sensitivity(model, val_loader, device, max_batches=4)

    print("\n=== 평가 결과 ===")
    print(f"  val_loss          : {val_loss:.4f}")
    print(f"  err_px (overall)  : {overall_err_px:.2f}")
    print(f"  err_px per guide  : {['%.1f' % g for g in guide_err]}")
    print(f"  intent_sensitivity: {sens:.3f}")


if __name__ == "__main__":
    main()
