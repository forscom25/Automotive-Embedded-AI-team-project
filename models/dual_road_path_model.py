"""
dual_road_path_model.py — 경로 기반 도로 추적 (5점 + intent + visibility mask)

기존 dual_road_model_resnet.py 의 1점 회귀에서 확장:
- 출력: 10-d (x 5개 × 2 cam, y 는 가이드 고정: 180/210/240/270/300)
- 입력: cam0, cam1 + intent (one-hot 3-d: L/S/R)
- Visibility mask: invisible 점은 학습 loss 에서 무시 (sentinel x=-1)
- Multi-intent 라벨링: 같은 페어의 다른 intent 는 별도 sample
- 팀별 이미지 폴더 (images_main / images_DG / images_SB) 자동 통합
"""

import glob
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 학습 시 가이드 y 가 고정 (640x360 영상 기준).
# label_web.py 의 GUIDE_YS 와 동일해야 함.
GUIDE_YS = [180, 210, 240, 270, 300]
N_PTS = len(GUIDE_YS)

# 원본 영상 해상도 (라벨 픽셀 단위 기준)
ORIG_W = 640
ORIG_H = 360

INTENTS = ["L", "S", "R"]
INTENT_TO_IDX = {it: i for i, it in enumerate(INTENTS)}
INTENT_FLIP = {0: 2, 1: 1, 2: 0}   # L ↔ R, S 유지


TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

TEST_TRANSFORMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


ANNOT_FILE_RE = re.compile(r"annotation_dual_(.+)\.txt$")


def parse_annot_filename(name):
    """annotation_dual_<ts>[_<tag>].txt -> (ts, tag) 또는 None."""
    m = ANNOT_FILE_RE.match(name)
    if not m:
        return None
    body = m.group(1)
    if "_" in body:
        ts, tag = body.split("_", 1)
    else:
        ts, tag = body, ""
    return ts, tag


def parse_points(s):
    """공백 구분 10 숫자 -> [(x, y)]*5. 실패 시 None.
    x < 0 = invisible."""
    toks = s.strip().split()
    if len(toks) != 2 * N_PTS:
        return None
    try:
        nums = [int(t) for t in toks]
    except ValueError:
        return None
    return [(nums[2 * i], nums[2 * i + 1]) for i in range(N_PTS)]


def normalize_x(x_pixel, w=ORIG_W):
    """x [0, W) -> [-1, +1]. invisible (x<0) 은 0.0 placeholder (mask 로 제외됨)."""
    if x_pixel < 0:
        return 0.0
    return 2.0 * (x_pixel / w - 0.5)


def denormalize_x(nx, w=ORIG_W):
    return max(0, min(w - 1, int((nx + 1.0) * 0.5 * w)))


class MultiDualPathDataset(torch.utils.data.Dataset):
    """팀별 이미지 폴더 + tag 별 annotation 통합 로드.

    image_dirs_by_tag: {tag: image_dir_abs_path}
        예: {"": "/path/images_main", "DG": "/path/images_DG", "SB": "/path/images_SB"}
    annotation_dir: 'dataset/annotations' (절대경로).

    각 (cam0, cam1, intent) 가 별도 sample (multi-intent 라벨 → 여러 sample).
    SKIP 라벨, <2 visible per cam 인 라벨은 무시.
    """

    def __init__(self, image_dirs_by_tag, annotation_dir,
                 transform=TRAIN_TRANSFORMS, random_flip=True,
                 intent_oversample=None):
        super().__init__()
        self.transform = transform
        self.random_flip = random_flip
        self.image_dirs_by_tag = dict(image_dirs_by_tag)
        # intent_oversample: {"L": 2, "S": 1, "R": 1} 처럼 intent 별 복제 배수.
        # None 또는 빈 dict 이면 원본 그대로. 1 미만 값은 1 로 clamp.
        self.intent_oversample = dict(intent_oversample or {})

        # (img_dir, cam0_rel, cam1_rel, intent_idx, pts0, pts1)
        self.data = []
        self.source_counts = {}
        self.intent_counts = {it: 0 for it in INTENTS}
        self.oversampled_counts = {it: 0 for it in INTENTS}
        self.skipped_lines = 0

        for path in sorted(glob.glob(os.path.join(
                annotation_dir, "annotation_dual_*.txt"))):
            parsed = parse_annot_filename(os.path.basename(path))
            if not parsed:
                continue
            ts, tag = parsed
            if tag not in self.image_dirs_by_tag:
                continue
            img_dir = self.image_dirs_by_tag[tag]
            cnt = 0
            with open(path) as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 4:
                        continue
                    cam0_rel, cam1_rel, intent = parts[0], parts[1], parts[2]
                    if intent not in INTENT_TO_IDX:
                        continue
                    if len(parts) == 4 and parts[3] == "SKIP":
                        self.skipped_lines += 1
                        continue
                    if len(parts) != 5:
                        continue
                    pts0 = parse_points(parts[3])
                    pts1 = parse_points(parts[4])
                    if pts0 is None or pts1 is None:
                        continue
                    v0 = sum(1 for x, _ in pts0 if x >= 0)
                    v1 = sum(1 for x, _ in pts1 if x >= 0)
                    if v0 < 2 or v1 < 2:
                        continue
                    self.data.append((
                        img_dir, cam0_rel, cam1_rel,
                        INTENT_TO_IDX[intent], pts0, pts1,
                    ))
                    self.intent_counts[intent] += 1
                    cnt += 1
            if cnt > 0:
                self.source_counts[os.path.basename(path)] = cnt

        if not self.data:
            raise RuntimeError(
                f"annotation 에 유효 라벨 0건. annotation_dir={annotation_dir}"
            )

        if self.intent_oversample:
            self._apply_oversample()

    def _apply_oversample(self):
        extra = []
        for entry in self.data:
            intent_idx = entry[3]
            intent_name = INTENTS[intent_idx]
            mult = max(1, int(self.intent_oversample.get(intent_name, 1)))
            if mult > 1:
                extra.extend([entry] * (mult - 1))
                self.oversampled_counts[intent_name] += (mult - 1)
        self.data.extend(extra)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_dir, cam0_rel, cam1_rel, intent_idx, pts0, pts1 = self.data[idx]
        p0 = os.path.join(img_dir, cam0_rel)
        p1 = os.path.join(img_dir, cam1_rel)
        img0 = Image.open(p0).convert("RGB")
        img1 = Image.open(p1).convert("RGB")

        # target / mask 구성 (10-d 각: cam0 5점 + cam1 5점)
        target0 = [normalize_x(x) for x, _ in pts0]
        target1 = [normalize_x(x) for x, _ in pts1]
        mask0 = [(x >= 0) for x, _ in pts0]
        mask1 = [(x >= 0) for x, _ in pts1]
        target = target0 + target1
        mask = mask0 + mask1

        if self.transform is not None:
            img0_t = self.transform(img0)
            img1_t = self.transform(img1)
        else:
            img0_t = transforms.ToTensor()(img0)
            img1_t = transforms.ToTensor()(img1)

        # ---- Flip aug (좌우 반전 + cam0↔cam1 swap + x 부호 반전 + intent L↔R) ----
        if self.random_flip and float(np.random.random()) > 0.5:
            new_img0 = torch.flip(img1_t, [-1])
            new_img1 = torch.flip(img0_t, [-1])
            img0_t, img1_t = new_img0, new_img1
            # target: cam1 의 점이 새 cam0 자리로, 부호 반전 (visible 만)
            new_target = (
                [-x if m else x for x, m in zip(target1, mask1)] +
                [-x if m else x for x, m in zip(target0, mask0)]
            )
            new_mask = mask1 + mask0
            target = new_target
            mask = new_mask
            intent_idx = INTENT_FLIP[intent_idx]

        target_t = torch.tensor(target, dtype=torch.float32)
        mask_t = torch.tensor(mask, dtype=torch.bool)
        intent_t = torch.tensor(intent_idx, dtype=torch.long)
        return img0_t, img1_t, intent_t, target_t, mask_t


class DualResNet18PathRegressor(nn.Module):
    """공유 ResNet18 backbone → cam0/cam1 각각 512-d feature →
    intent(3-d one-hot) concat → MLP → 10-d (x×5 × 2 cam)."""

    FEATURE_DIM = 512
    N_INTENTS = 3

    def __init__(self, pretrained=True, freeze_backbone=False,
                 head_hidden=256, head_dropout=0.3, n_pts=N_PTS):
        super().__init__()
        if pretrained:
            base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            base = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-1])

        out_dim = n_pts * 2                        # 5 × 2 cam = 10
        in_dim = self.FEATURE_DIM * 2 + self.N_INTENTS

        if head_hidden and head_hidden > 0:
            self.fc = nn.Sequential(
                nn.Linear(in_dim, head_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, out_dim),
            )
        else:
            self.fc = nn.Linear(in_dim, out_dim)

        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def encode(self, x):
        f = self.backbone(x)
        return torch.flatten(f, 1)

    def forward(self, cam0, cam1, intent_idx):
        f0 = self.encode(cam0)
        f1 = self.encode(cam1)
        iv = F.one_hot(intent_idx, num_classes=self.N_INTENTS).float()
        return self.fc(torch.cat([f0, f1, iv], dim=1))


def masked_smooth_l1_loss(pred, target, mask):
    """pred, target: (B, 10).  mask: (B, 10) bool.
    invisible 점 (mask=False) 은 loss 기여 0."""
    diff = F.smooth_l1_loss(pred, target, reduction="none")
    mask_f = mask.float()
    return (diff * mask_f).sum() / mask_f.sum().clamp(min=1)
