"""
train_path_dual_resnet.py — 경로 기반 도로 추적 학습 (5점 + intent + visibility)

새 라벨 포맷:
  cam0_rel  cam1_rel  intent(L/S/R)  pts0 (10 숫자)  pts1 (10 숫자)
  invisible 점은 x = -1 sentinel.

팀별 이미지 폴더 통합:
  - dataset/images_main + annotation_dual_<ts>.txt           (tag="")
  - dataset/images_DG   + annotation_dual_<ts>_DG.txt        (tag="DG")
  - dataset/images_SB   + annotation_dual_<ts>_SB.txt        (tag="SB")

저장:
  project/road_following_path_resnet18_model.pth
  project/road_following_path_resnet18_history.json

옵션:
  --overfit          16 페어로 50 epoch (sanity check)
  --epochs N         epoch 수 override
  --batch N          batch size override
"""

import argparse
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
from torch.utils.data import DataLoader, Subset, random_split

from models.dual_road_path_model import (
    MultiDualPathDataset, DualResNet18PathRegressor,
    TRAIN_TRANSFORMS, TEST_TRANSFORMS, masked_smooth_l1_loss,
    INTENTS, ORIG_W,
)


# ---- 경로 ----
ANNOT_DIR = os.path.join(PROJECT_DIR, "dataset", "annotations")
IMAGE_DIRS_BY_TAG = {
    "":   os.path.join(PROJECT_DIR, "dataset", "images_main"),
    "DG": os.path.join(PROJECT_DIR, "dataset", "images_DG"),
    "SB": os.path.join(PROJECT_DIR, "dataset", "images_SB"),
}
MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_path_resnet18_model.pth")
HISTORY_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_path_resnet18_history.json")

# ---- 하이퍼파라미터 ----
BATCH_SIZE = 16
NUM_EPOCHS = 60
LR = 1e-4
WEIGHT_DECAY = 1e-5
TRAIN_RATIO = 0.85
SEED = 42
NUM_WORKERS = 2
PIN_MEMORY = True
PRETRAINED = True
FREEZE_BACKBONE = False
HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.3


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def per_guide_pixel_err(all_abs_px, all_mask):
    """guide line 별 평균 픽셀 오차.
    all_abs_px, all_mask: (N, 10). cam0 5점 + cam1 5점 순.
    반환: list[5] (각 guide 의 양 카메라 합산 평균)
    """
    out = []
    for i in range(5):
        idxs = [i, 5 + i]
        d = all_abs_px[:, idxs]
        m = all_mask[:, idxs]
        n = m.sum().item()
        out.append(float((d * m.float()).sum().item()) / max(n, 1))
    return out


def intent_sensitivity(model, loader, device, max_batches=4):
    """동일 batch 의 cam0/cam1 에 intent 만 바꿔가며 출력 차이.
    > 0.05 정도면 intent 신호가 의미 있게 학습된 것."""
    model.eval()
    diffs = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches: break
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
    global BATCH_SIZE, NUM_EPOCHS, NUM_WORKERS, LR
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit", action="store_true",
                        help="16 페어로 50 epoch (sanity check)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None,
                        help="DataLoader num_workers. 메모리 부족 시 0 권장 (subprocess 없음)")
    parser.add_argument("--resume-from", type=int, default=None, dest="resume_from",
                        help="이전 학습 이어가기. 지정한 epoch 부터 시작. "
                             "model.pth 자동 로드. history.json 있으면 append, 없으면 새로.")
    parser.add_argument("--load-only", action="store_true", dest="load_only",
                        help="기존 model.pth 가중치만 로드, scheduler/epoch 새로 시작. "
                             "Fine-tuning 용. annotation 수정 후 빠르게 재학습할 때.")
    parser.add_argument("--lr", type=float, default=None,
                        help="learning rate override (fine-tune 시 작게: 5e-5 권장)")
    parser.add_argument("--oversample-l", type=int, default=1, dest="oversample_l",
                        help="train set 에서 intent=L 샘플을 N 배 복제 (val 은 변경 없음). "
                             "L 데이터 부족 보완용. 기본 1 (복제 없음).")
    parser.add_argument("--oversample-s", type=int, default=1, dest="oversample_s",
                        help="train set 에서 intent=S 샘플을 N 배 복제. 기본 1.")
    parser.add_argument("--oversample-r", type=int, default=1, dest="oversample_r",
                        help="train set 에서 intent=R 샘플을 N 배 복제. 기본 1.")
    parser.add_argument("--no-flip", action="store_true", dest="no_flip",
                        help="좌우 flip augmentation 비활성화. "
                             "intent 비율을 oversample 만으로 제어할 때 권장 "
                             "(flip 으로 R→합성L 변환이 일어나면 oversample 효과가 희석됨).")
    args = parser.parse_args()
    if args.epochs: NUM_EPOCHS = args.epochs
    if args.batch:  BATCH_SIZE = args.batch
    if args.workers is not None: NUM_WORKERS = args.workers
    if args.lr is not None: LR = args.lr
    if args.overfit:
        NUM_EPOCHS = 50

    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    use_flip = not args.no_flip
    full_train = MultiDualPathDataset(
        IMAGE_DIRS_BY_TAG, ANNOT_DIR,
        transform=TRAIN_TRANSFORMS, random_flip=use_flip,
    )
    print(f"flip augmentation: {'ON' if use_flip else 'OFF'}")
    full_eval = MultiDualPathDataset(
        IMAGE_DIRS_BY_TAG, ANNOT_DIR,
        transform=TEST_TRANSFORMS, random_flip=False,
    )
    n = len(full_train)
    print(f"\nsamples total = {n}")
    print(f"intent 분포: {full_train.intent_counts}")
    print(f"SKIP 라인 (제외됨): {full_train.skipped_lines}")
    print("annotation 파일별 라벨 수:")
    for fn, c in sorted(full_train.source_counts.items()):
        print(f"  {fn}: {c}")

    if args.overfit:
        # 같은 16개로 train/val 모두 (overfit 가능한지 확인)
        idxs = list(range(min(16, n)))
        train_ds = Subset(full_train, idxs)
        val_ds = Subset(full_eval, idxs)
        print(f"\n[OVERFIT MODE] {len(idxs)} 샘플로만 학습/검증 — loss → 0 이면 모델/loss 정상")
    else:
        n_train = int(n * TRAIN_RATIO)
        n_val = n - n_train
        print(f"train={n_train}, val={n_val}")
        gen = torch.Generator().manual_seed(SEED)
        train_idx, val_idx = random_split(range(n), [n_train, n_val], generator=gen)
        train_idx = list(train_idx)
        val_idx = list(val_idx)

        oversample_map = {"L": args.oversample_l,
                          "S": args.oversample_s,
                          "R": args.oversample_r}
        if any(m > 1 for m in oversample_map.values()):
            extra = []
            added = {it: 0 for it in INTENTS}
            for i in train_idx:
                intent_idx = full_train.data[i][3]
                intent_name = INTENTS[intent_idx]
                mult = max(1, oversample_map[intent_name])
                if mult > 1:
                    extra.extend([i] * (mult - 1))
                    added[intent_name] += (mult - 1)
            train_idx.extend(extra)
            print(f"oversample 적용: {oversample_map} → 추가 샘플 {added}")
            print(f"oversample 후 train={len(train_idx)} (val 은 변경 없음)")

        train_ds = Subset(full_train, train_idx)
        val_ds = Subset(full_eval, val_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
                              drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    model = DualResNet18PathRegressor(
        pretrained=PRETRAINED, freeze_backbone=FREEZE_BACKBONE,
        head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT,
    ).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nmodel: DualResNet18PathRegressor  "
          f"params {n_total/1e6:.1f}M  trainable {n_train_p/1e3:.1f}K  "
          f"(freeze_backbone={FREEZE_BACKBONE})\n")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS,
    )

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    history = {
        "train_loss": [], "val_loss": [],
        "val_err_px": [], "val_err_px_per_guide": [],
        "intent_sensitivity": [],
    }
    best_val = float("inf")
    start_epoch = 1

    # ---- Fine-tune 모드 (load-only): weight 만 가져오고 scheduler/epoch 초기화 ----
    if args.load_only:
        if not os.path.exists(MODEL_PATH):
            print(f"[error] --load-only 지정했지만 model 파일 없음: {MODEL_PATH}")
            return
        sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(sd)
        print(f"[load-only] 모델 가중치 로드: {MODEL_PATH}")
        print(f"[load-only] scheduler/epoch/history 초기화. "
              f"epoch 1/{NUM_EPOCHS} 부터 fresh fine-tune.")
        print(f"[load-only] LR={LR:.0e}\n")
        # history 는 새로 시작 (기존 60-epoch 학습 결과와 별개 trajectory)

    # ---- Resume 처리 ----
    elif args.resume_from is not None:
        if not os.path.exists(MODEL_PATH):
            print(f"[error] --resume-from 지정했지만 model 파일 없음: {MODEL_PATH}")
            return
        sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(sd)
        print(f"[resume] 모델 가중치 로드: {MODEL_PATH}")
        start_epoch = max(1, args.resume_from)

        # 기존 history append (있으면)
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH) as f:
                prev = json.load(f)
            for k in history:
                if k in prev:
                    history[k] = prev[k]
            if history["val_loss"]:
                best_val = min(history["val_loss"])
            print(f"[resume] history 로드: {len(history['train_loss'])} epoch, "
                  f"best val = {best_val:.4f}")
        else:
            print(f"[resume] history 없음 — epoch {start_epoch} 부터 새로 기록")

        # Cosine scheduler 의 lr 을 start_epoch 위치까지 진행
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"[resume] scheduler 진행 → 현재 lr = {optimizer.param_groups[0]['lr']:.2e}")
        print(f"[resume] epoch {start_epoch}/{NUM_EPOCHS} 부터 계속\n")

    t0 = time.time()

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        # ---- train ----
        model.train()
        train_loss_sum, n_seen = 0.0, 0
        for cam0, cam1, intent, target, mask in train_loader:
            cam0 = cam0.to(device, non_blocking=True)
            cam1 = cam1.to(device, non_blocking=True)
            intent = intent.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            pred = model(cam0, cam1, intent)
            loss = masked_smooth_l1_loss(pred, target, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = cam0.size(0)
            train_loss_sum += loss.item() * bs
            n_seen += bs
        train_loss = train_loss_sum / max(n_seen, 1)

        # ---- val ----
        model.eval()
        val_loss_sum, n_v = 0.0, 0
        all_abs_px = []
        all_mask = []
        with torch.no_grad():
            for cam0, cam1, intent, target, mask in val_loader:
                cam0 = cam0.to(device, non_blocking=True)
                cam1 = cam1.to(device, non_blocking=True)
                intent = intent.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                pred = model(cam0, cam1, intent)
                loss = masked_smooth_l1_loss(pred, target, mask)
                bs = cam0.size(0)
                val_loss_sum += loss.item() * bs
                n_v += bs
                abs_px = (pred - target).abs() * 0.5 * ORIG_W
                all_abs_px.append(abs_px.cpu())
                all_mask.append(mask.cpu())
        val_loss = val_loss_sum / max(n_v, 1)

        all_abs_px = torch.cat(all_abs_px, dim=0)
        all_mask = torch.cat(all_mask, dim=0)
        guide_err = per_guide_pixel_err(all_abs_px, all_mask)
        overall_err_px = float(np.mean(guide_err))

        sens = intent_sensitivity(model, val_loader, device, max_batches=4)

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_err_px"].append(overall_err_px)
        history["val_err_px_per_guide"].append(guide_err)
        history["intent_sensitivity"].append(sens)

        elapsed = time.time() - t0
        flag = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            flag = " *best"

        pg_str = "/".join(f"{e:4.0f}" for e in guide_err)
        print(f"epoch {epoch:3d}/{NUM_EPOCHS}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"err_px={overall_err_px:5.1f} (guides {pg_str})  "
              f"sens={sens:.3f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}  "
              f"t={elapsed:5.0f}s{flag}", flush=True)

        # ---- 매 epoch history 저장 (OOM / 중단 대비) ----
        try:
            tmp = HISTORY_PATH + ".tmp"
            with open(tmp, "w") as f:
                json.dump(history, f, indent=2)
            os.replace(tmp, HISTORY_PATH)
        except Exception as e:
            print(f"[warn] history 저장 실패: {e}", flush=True)

    print()
    print("=" * 70)
    print(f"학습 종료. best val loss = {best_val:.4f}")
    print(f"모델: {MODEL_PATH}")
    print(f"히스토리: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
