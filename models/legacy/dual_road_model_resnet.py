"""
Dual-input road following: shared ResNet18 backbone + late fusion FC.

팀원의 AlexNet 버전(dual_road_model.py)과 동일한 입력/출력 포맷을 유지하여
공정한 비교가 가능하도록 설계. 백본만 ResNet18로 교체.

- 입력: cam0 (224x224), cam1 (224x224) RGB, ImageNet normalize
- 출력: 4-d [(x0, y0, x1, y1)] 각각 [-1, +1] 정규화 좌표
- 라벨: project/dataset/annotation_dual_*.txt 여러 개 동시 로드 가능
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


class MultiDualCenterDataset(torch.utils.data.Dataset):
    """여러 annotation 파일을 한꺼번에 로드.

    annotation_paths: str 또는 list[str]
        각 파일 포맷: <cam0_rel>\\t<cam1_rel>\\t<x0>\\t<y0>\\t<x1>\\t<y1>
    """

    def __init__(self, annotation_paths, image_dir,
                 transform=TRAIN_TRANSFORMS, random_flip=True):
        super().__init__()
        if isinstance(annotation_paths, str):
            annotation_paths = [annotation_paths]
        self.image_dir = image_dir
        self.transform = transform
        self.random_flip = random_flip

        self.data = []
        self.source_counts = {}  # 파일별 라벨 개수 (디버깅용)
        for ap in annotation_paths:
            cnt = 0
            with open(ap, "r") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) != 6:
                        continue  # SKIP 등 무시
                    cam0_rel, cam1_rel = parts[0], parts[1]
                    try:
                        x0, y0, x1, y1 = (int(parts[2]), int(parts[3]),
                                          int(parts[4]), int(parts[5]))
                    except ValueError:
                        continue
                    self.data.append((cam0_rel, cam1_rel, x0, y0, x1, y1))
                    cnt += 1
            self.source_counts[os.path.basename(ap)] = cnt

        if not self.data:
            raise RuntimeError(
                f"annotation 에 유효 라벨 0건: {annotation_paths}"
            )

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


class DualResNet18Regressor(nn.Module):
    """ResNet18 backbone(가중치 공유)로 cam0/cam1 각각 512-d feature 추출 →
    concat(1024) → MLP head → (x0, y0, x1, y1) 회귀."""

    FEATURE_DIM = 512  # ResNet18 avgpool 출력 차원

    def __init__(self, pretrained=True, freeze_backbone=False,
                 head_hidden=256, head_dropout=0.3):
        super().__init__()
        if pretrained:
            base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            base = models.resnet18(weights=None)
        # 마지막 fc(512->1000) 제외, conv + bn + avgpool 까지 사용
        self.backbone = nn.Sequential(*list(base.children())[:-1])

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
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        """backbone 동결 시 BN running stats 도 고정되도록 항상 eval."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def encode(self, x):
        f = self.backbone(x)            # (B, 512, 1, 1)
        return torch.flatten(f, 1)      # (B, 512)

    def forward(self, cam0, cam1):
        f0 = self.encode(cam0)
        f1 = self.encode(cam1)
        f = torch.cat([f0, f1], dim=1)  # (B, 1024)
        return self.fc(f)


def denormalize_xy(nx, ny, w, h):
    """모델 출력 [-1, +1] → 원본 픽셀 좌표 (clip 포함)."""
    px = int((nx + 1.0) * 0.5 * w)
    py = int((ny + 1.0) * 0.5 * h)
    return max(0, min(w - 1, px)), max(0, min(h - 1, py))
