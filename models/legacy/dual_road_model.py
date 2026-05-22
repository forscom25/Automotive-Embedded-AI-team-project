"""
Dual-input road following: shared AlexNet backbone + late fusion FC.

- 입력: cam0 (224x224), cam1 (224x224) RGB, ImageNet normalize
- 출력: 4-d [(x0, y0, x1, y1)] 각각 [-1, +1] 정규화 좌표
- 라벨 포맷: project/dataset/annotation_dual.txt
    <cam0_rel>\\t<cam1_rel>\\t<x0>\\t<y0>\\t<x1>\\t<y1>
  cam0_rel/cam1_rel 는 project/dataset/images/ 기준 상대경로.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


INPUT_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 학습 시 transform (ColorJitter 살짝 — 신호등 학습 아니라 hue 도 OK)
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


class DualCenterDataset(torch.utils.data.Dataset):
    """annotation_dual.txt 한 줄당 (cam0_img, cam1_img, label) 반환.

    label = torch.Tensor([nx0, ny0, nx1, ny1])  각각 [-1, +1] 정규화 좌표.

    random_flip=True 면 두 이미지 가로 뒤집기 + x 라벨 부호 반전 (mirror 증강).
    """

    def __init__(self, annotation_path, image_dir,
                 transform=TRAIN_TRANSFORMS, random_flip=True):
        super().__init__()
        self.image_dir = image_dir
        self.transform = transform
        self.random_flip = random_flip

        self.data = []
        with open(annotation_path, "r") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 6:
                    continue  # SKIP 항목 등 무시
                cam0_rel, cam1_rel = parts[0], parts[1]
                try:
                    x0, y0, x1, y1 = (int(parts[2]), int(parts[3]),
                                      int(parts[4]), int(parts[5]))
                except ValueError:
                    continue
                self.data.append((cam0_rel, cam1_rel, x0, y0, x1, y1))

        if not self.data:
            raise RuntimeError(f"annotation 에 유효 라벨 0건: {annotation_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        cam0_rel, cam1_rel, x0, y0, x1, y1 = self.data[idx]
        p0 = os.path.join(self.image_dir, cam0_rel)
        p1 = os.path.join(self.image_dir, cam1_rel)
        img0 = Image.open(p0).convert("RGB")
        img1 = Image.open(p1).convert("RGB")

        w0, h0 = img0.width, img0.height
        w1, h1 = img1.width, img1.height

        # 픽셀 좌표 → [-1, +1]
        nx0 = 2.0 * (x0 / w0 - 0.5)
        ny0 = 2.0 * (y0 / h0 - 0.5)
        nx1 = 2.0 * (x1 / w1 - 0.5)
        ny1 = 2.0 * (y1 / h1 - 0.5)

        if self.transform is not None:
            img0 = self.transform(img0)
            img1 = self.transform(img1)

        if self.random_flip and float(np.random.random()) > 0.5:
            img0 = torch.flip(img0, [-1])
            img1 = torch.flip(img1, [-1])
            nx0 = -nx0
            nx1 = -nx1

        label = torch.tensor([nx0, ny0, nx1, ny1], dtype=torch.float32)
        return img0, img1, label


class DualAlexNetRegressor(nn.Module):
    """AlexNet backbone을 공유하여 두 이미지에서 각각 4096-d feature 추출 →
    concat → Linear(8192, 4) 로 (x0, y0, x1, y1) 회귀."""

    FEATURE_DIM = 4096

    def __init__(self, pretrained=True, freeze_backbone=False,
                 head_hidden=256, head_dropout=0.3):
        super().__init__()
        if pretrained:
            base = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        else:
            base = models.alexnet(weights=None)
        # backbone = features + avgpool + classifier[0:6] (= 마지막 Linear 4096->1000 제외)
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier_head = nn.Sequential(*list(base.classifier.children())[:6])

        # late fusion + MLP head (capacity ↑ for fine-grained position)
        # head_hidden=0 면 단층 linear 로 fallback
        if head_hidden and head_hidden > 0:
            self.fc = nn.Sequential(
                nn.Linear(self.FEATURE_DIM * 2, head_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, 4),
            )
        else:
            self.fc = nn.Linear(self.FEATURE_DIM * 2, 4)

        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False
            for p in self.classifier_head.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        """backbone 동결 시 features/classifier_head 는 항상 eval (dropout off)."""
        super().train(mode)
        if self.freeze_backbone:
            self.features.eval()
            self.classifier_head.eval()
        return self

    def encode(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier_head(x)
        return x

    def forward(self, cam0, cam1):
        f0 = self.encode(cam0)
        f1 = self.encode(cam1)
        f = torch.cat([f0, f1], dim=1)
        return self.fc(f)


def denormalize_xy(nx, ny, w, h):
    """모델 출력 [-1, +1] → 원본 픽셀 좌표 (clip 포함)."""
    px = int((nx + 1.0) * 0.5 * w)
    py = int((ny + 1.0) * 0.5 * h)
    return max(0, min(w - 1, px)), max(0, min(h - 1, py))
