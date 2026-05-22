"""
경로 모델 학습 history 분석 + 시각화.

train_path_dual_resnet.py 가 저장한 road_following_path_resnet18_history.json 을 읽어:
- Loss 곡선 (train vs val, log scale)
- Per-guide pixel error 추이 (y=180/210/240/270/300 별)
- Intent sensitivity 추이 (intent 학습 정도)
- 최종 통계 + 추천 사항

저장:  project/road_following_path_history.png
실행:  $ python3 project/plot_path_training_history.py
"""

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HISTORY_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_path_resnet18_history.json")
OUTPUT_PNG = os.path.join(PROJECT_DIR, "weights", "road_following_path_history.png")

# 가이드 y 좌표 (label)
GUIDE_YS = [180, 210, 240, 270, 300]
GUIDE_LABELS = [f"y={y}" for y in GUIDE_YS]
GUIDE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def load_history():
    if not os.path.exists(HISTORY_PATH):
        print(f"[error] history 파일 없음: {HISTORY_PATH}")
        print("        학습이 아직 안 끝났거나, 다른 경로에 저장됐을 수 있음.")
        sys.exit(1)
    with open(HISTORY_PATH) as f:
        return json.load(f)


def summarize(hist):
    """학습 결과 요약 + 추천 사항."""
    train = hist["train_loss"]
    val = hist["val_loss"]
    err_px = hist["val_err_px"]
    sens = hist["intent_sensitivity"]
    n_ep = len(train)

    best_idx = int(np.argmin(val))
    best_val = val[best_idx]
    final_train = train[-1]
    final_val = val[-1]
    final_err = err_px[-1]
    final_sens = sens[-1]
    max_sens = max(sens)
    max_sens_idx = int(np.argmax(sens))

    print("=" * 72)
    print("학습 결과 요약")
    print("=" * 72)
    print(f"  총 epoch:        {n_ep}")
    print(f"  best val loss:   {best_val:.4f}  (epoch {best_idx + 1})")
    print(f"  final train:     {final_train:.4f}")
    print(f"  final val:       {final_val:.4f}")
    print(f"  final err_px:    {final_err:.1f}  ({final_err / 6.4:.1f}% of 640 width)")
    print(f"  final sens:      {final_sens:.3f}  (max {max_sens:.3f} @ epoch {max_sens_idx + 1})")

    # per-guide 마지막 값
    last_pg = hist["val_err_px_per_guide"][-1]
    if isinstance(last_pg, dict):
        pg = [last_pg[str(i)] if str(i) in last_pg else last_pg.get(i, 0)
              for i in range(5)]
    else:
        pg = list(last_pg)
    print(f"  per-guide err:   " +
          "  ".join(f"y={GUIDE_YS[i]}={pg[i]:.1f}px" for i in range(5)))

    print()
    print("=" * 72)
    print("진단")
    print("=" * 72)

    # Overfit / underfit
    overfit_ratio = final_val / max(final_train, 1e-6)
    if overfit_ratio > 1.8:
        print(f"  ⚠ Overfit 의심: val/train = {overfit_ratio:.2f}.")
        print(f"     → augmentation 강화, dropout ↑, 또는 epoch ↓ 고려")
    elif overfit_ratio < 0.95:
        print(f"  • underfit 또는 정규화 강함: val/train = {overfit_ratio:.2f}")
    else:
        print(f"  ✓ 적절한 train/val 균형 (val/train = {overfit_ratio:.2f})")

    # Intent sensitivity
    if max_sens < 0.05:
        print(f"  ⚠ Intent sensitivity 매우 낮음 ({max_sens:.3f}) — 모델이 intent 무시 중.")
        print(f"     → 회전교차로 데이터 추가, L/R intent oversampling 검토")
    elif max_sens < 0.15:
        print(f"  △ Intent sensitivity 보통 ({max_sens:.3f}) — 학습은 됐지만 약함")
    else:
        print(f"  ✓ Intent sensitivity 양호 ({max_sens:.3f}) — intent 입력 의미 있게 학습됨")

    # 수렴
    last_10_val = val[-10:] if n_ep >= 10 else val
    if last_10_val:
        spread = max(last_10_val) - min(last_10_val)
        if spread / max(last_10_val) > 0.1:
            print(f"  △ 마지막 10 epoch val 변동 큼 ({spread:.4f}) — LR 더 줄여보거나 epoch 늘리기")
        else:
            print(f"  ✓ 수렴 안정 (마지막 10 epoch val spread = {spread:.4f})")

    # 픽셀 오차
    if final_err < 15:
        print(f"  ✓ 픽셀 오차 우수 ({final_err:.1f}px = {final_err/6.4:.1f}% of width)")
    elif final_err < 30:
        print(f"  ✓ 픽셀 오차 양호 ({final_err:.1f}px)")
    else:
        print(f"  △ 픽셀 오차 큰 편 ({final_err:.1f}px) — 데이터 보강 또는 학습 길이 ↑")

    # Best 가 마지막에서 멀면 early stopping 추천
    if best_idx < n_ep * 0.6:
        print(f"  △ best epoch {best_idx + 1} 이 전체 {n_ep} 의 {best_idx/n_ep*100:.0f}% 지점")
        print(f"     → epoch {n_ep} 까지 가지 않고도 됐다는 신호. 다음엔 짧게.")

    return {
        "best_idx": best_idx,
        "best_val": best_val,
        "final_err": final_err,
        "final_sens": final_sens,
    }


def plot(hist, summary):
    n_ep = len(hist["train_loss"])
    x = np.arange(1, n_ep + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Path-Following ResNet18 Training History",
                 fontsize=14, fontweight="bold")

    # 1) Loss
    ax = axes[0, 0]
    ax.plot(x, hist["train_loss"], label="train", color="#1f77b4", lw=1.8)
    ax.plot(x, hist["val_loss"], label="val", color="#d62728", lw=1.8)
    ax.axvline(summary["best_idx"] + 1, color="green", ls="--", alpha=0.5,
               label=f"best epoch {summary['best_idx']+1}")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("smooth-L1 loss (log)")
    ax.set_title("Loss (lower = better)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2) Overall err_px
    ax = axes[0, 1]
    ax.plot(x, hist["val_err_px"], color="#ff7f0e", lw=1.8)
    ax.axvline(summary["best_idx"] + 1, color="green", ls="--", alpha=0.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("pixel error (avg)")
    ax.set_title(f"Val Pixel Error  (final {summary['final_err']:.1f}px)")
    ax.grid(True, alpha=0.3)

    # 3) Per-guide err_px
    ax = axes[1, 0]
    per_guide_history = hist["val_err_px_per_guide"]
    for i in range(5):
        ys = []
        for d in per_guide_history:
            if isinstance(d, dict):
                v = d.get(str(i), d.get(i, np.nan))
            else:
                v = d[i] if i < len(d) else np.nan
            ys.append(v)
        ax.plot(x, ys, label=GUIDE_LABELS[i], color=GUIDE_COLORS[i], lw=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("pixel error")
    ax.set_title("Per-guide Pixel Error (멀리 y=180 → 가까이 y=300)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    # 4) Intent sensitivity
    ax = axes[1, 1]
    ax.plot(x, hist["intent_sensitivity"], color="#2ca02c", lw=1.8)
    ax.axhline(0.05, color="gray", ls=":", alpha=0.5, label="min 권장 (0.05)")
    ax.axhline(0.15, color="gray", ls="--", alpha=0.5, label="양호 (0.15)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("|out_L − out_R|.mean()")
    ax.set_title(f"Intent Sensitivity  (final {summary['final_sens']:.3f})")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUTPUT_PNG, dpi=100, bbox_inches="tight")
    print(f"\n그래프 저장: {OUTPUT_PNG}")


def main():
    hist = load_history()
    summary = summarize(hist)
    plot(hist, summary)


if __name__ == "__main__":
    main()
