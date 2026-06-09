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
import torch.nn.functional as F

from kws_stream.audio_features import N_MELS, N_FRAMES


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


# =====================================================================
#  StreamingKWS — 프레임 동기(causal) 스트리밍 검출기
#  통단어 분류기(KWSModel)와 달리 입력 (B, N_MELS, T) 의 매 프레임마다
#  명령별 logit 을 출력 → (B, T, n_commands). 인과적(미래 프레임 안 봄)이라
#  ring buffer 로 실시간 스트리밍 가능. 학습은 max-pool BCE(weakly-supervised).
#  background 는 별도 클래스가 아니라 "모든 logit 이 낮음" = 무발화로 표현.
# =====================================================================


class CausalConv1d(nn.Module):
    """좌측만 zero-pad 하는 인과 conv (출력 길이 = 입력 길이, 미래 미참조)."""

    def __init__(self, in_ch, out_ch, k, dilation=1, groups=1, bias=True):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, k, dilation=dilation,
                              groups=groups, bias=bias)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class DSTCNBlock(nn.Module):
    """depthwise-separable 인과 TCN 블록 (+residual).

    causal depthwise(3x1, dilation) → BN → ReLU → pointwise(1x1) → BN → ReLU.
    """

    def __init__(self, ch, k=3, dilation=1, use_bn=True, dropout=0.0):
        super().__init__()
        self.dw = CausalConv1d(ch, ch, k, dilation=dilation, groups=ch, bias=not use_bn)
        self.bn1 = nn.BatchNorm1d(ch) if use_bn else nn.Identity()
        self.pw = nn.Conv1d(ch, ch, 1, bias=not use_bn)
        self.bn2 = nn.BatchNorm1d(ch) if use_bn else nn.Identity()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.act(self.bn1(self.dw(x)))
        y = self.act(self.bn2(self.pw(y)))
        return x + self.drop(y)


class StreamingKWS(nn.Module):
    """프레임 동기 스트리밍 KWS.

    입력 : (B, N_MELS, T) log-mel(+CMVN)
    출력 : (B, T, n_commands) 프레임별 logit (sigmoid 전, multi-label)
    """

    def __init__(self, n_commands=6, n_mels=N_MELS, channels=64, kernel=3,
                 dilations=(1, 2, 4, 8, 16, 32), use_bn=True, dropout=0.1):
        super().__init__()
        self.cfg = dict(n_commands=n_commands, n_mels=n_mels, channels=channels,
                        kernel=kernel, dilations=tuple(dilations),
                        use_bn=use_bn, dropout=dropout)
        self.in_proj = nn.Sequential(
            nn.Conv1d(n_mels, channels, 1),
            nn.BatchNorm1d(channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([
            DSTCNBlock(channels, kernel, d, use_bn, dropout) for d in dilations
        ])
        self.head = nn.Conv1d(channels, n_commands, 1)

    def forward(self, x):
        # x: (B, N_MELS, T)
        h = self.in_proj(x)
        for b in self.blocks:
            h = b(h)
        z = self.head(h)                 # (B, n_commands, T)
        return z.transpose(1, 2)         # (B, T, n_commands)

    @property
    def receptive_field(self):
        k = self.cfg["kernel"]
        return 1 + sum((k - 1) * d for d in self.cfg["dilations"])


def build_streaming_model(cfg: dict, n_commands=6) -> StreamingKWS:
    """config/model_cfg dict → StreamingKWS.

    인식 키: n_commands, n_mels, channels, kernel, dilations, use_bn/batch_norm, dropout.
    """
    return StreamingKWS(
        n_commands=int(cfg.get("n_commands", n_commands)),
        n_mels=int(cfg.get("n_mels", N_MELS)),
        channels=int(cfg.get("channels", 64)),
        kernel=int(cfg.get("kernel", 3)),
        dilations=tuple(cfg.get("dilations", (1, 2, 4, 8, 16, 32))),
        use_bn=bool(cfg.get("use_bn", cfg.get("batch_norm", True))),
        dropout=float(cfg.get("dropout", 0.1)),
    )


if __name__ == "__main__":
    for arch in ("plain", "dscnn"):
        for use_bn in (False, True):
            m = KWSModel(use_bn=use_bn, dropout=0.3, arch=arch)
            n_p = sum(p.numel() for p in m.parameters())
            y = m(torch.randn(2, 1, N_MELS, N_FRAMES))
            print(f"arch={arch:5} bn={use_bn!s:5}  params={n_p/1e3:6.1f}K  out={tuple(y.shape)}")

    # streaming model 자가 점검
    sm = StreamingKWS()
    n_p = sum(p.numel() for p in sm.parameters())
    T = 301
    out = sm(torch.randn(2, N_MELS, T))
    print(f"StreamingKWS  params={n_p/1e3:6.1f}K  RF={sm.receptive_field}fr "
          f"(~{sm.receptive_field*0.01:.2f}s)  out={tuple(out.shape)}")
