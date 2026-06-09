"""
model_kws.py — KWS 분류 모델 (from scratch, 사전학습 가중치 0).

ablation 을 위해 한 클래스로 여러 변형을 표현:
  - use_bn   : BatchNorm on/off          (Stage 3)
  - dropout  : FC 앞 Dropout 비율         (Stage 5)
  - arch     : "plain" | "dscnn"          (Stage 8, depthwise separable)

입력 : (B, 1, N_MELS=64, N_FRAMES=151)  ← audio_features.wav_to_logmel
출력 : (B, n_classes=7)  logits (softmax 전)

baseline(Stage 0) = Plain CNN, BN/Dropout 없음.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from kws.audio_features import N_MELS, N_FRAMES


def _conv_block(in_ch, out_ch, use_bn=False, arch="plain"):
    """Conv → (BN) → ReLU → MaxPool(2) 블록.

    arch="dscnn": depthwise separable conv (MobileNet 스타일, 파라미터 ↓).
    """
    layers = []
    if arch == "dscnn":
        # depthwise (채널별 3x3) + pointwise (1x1 채널 믹싱)
        layers.append(nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(in_ch))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_ch, out_ch, 1, bias=not use_bn))
    else:
        layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not use_bn))
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class KWSModel(nn.Module):
    def __init__(self, n_classes=7, use_bn=False, dropout=0.0,
                 arch="plain", channels=(32, 64, 128)):
        super().__init__()
        self.cfg = dict(n_classes=n_classes, use_bn=use_bn,
                        dropout=dropout, arch=arch, channels=tuple(channels))

        c1, c2, c3 = channels
        # 첫 블록은 항상 plain conv (입력 채널 1 의 depthwise 는 의미 없음)
        self.features = nn.Sequential(
            _conv_block(1, c1, use_bn=use_bn, arch="plain"),
            _conv_block(c1, c2, use_bn=use_bn, arch=arch),
            _conv_block(c2, c3, use_bn=use_bn, arch=arch),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(c3, n_classes)

    def forward(self, x):
        # x: (B, 1, N_MELS, N_FRAMES)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def build_model(cfg: dict, n_classes=7) -> KWSModel:
    """ablation config dict → KWSModel.

    인식 키: arch, batch_norm/use_bn, dropout, channels.
    """
    return KWSModel(
        n_classes=n_classes,
        use_bn=bool(cfg.get("batch_norm", cfg.get("use_bn", False))),
        dropout=float(cfg.get("dropout", 0.0)),
        arch=cfg.get("arch", "plain"),
        channels=tuple(cfg.get("channels", (32, 64, 128))),
    )


if __name__ == "__main__":
    for arch in ("plain", "dscnn"):
        for use_bn in (False, True):
            m = KWSModel(use_bn=use_bn, dropout=0.3, arch=arch)
            n_p = sum(p.numel() for p in m.parameters())
            y = m(torch.randn(2, 1, N_MELS, N_FRAMES))
            print(f"arch={arch:5} bn={use_bn!s:5}  params={n_p/1e3:6.1f}K  out={tuple(y.shape)}")
