"""
plot_results.py — ablation 결과 시각화 (발표 자료).

sklearn 없이 matplotlib + numpy 만 사용.

입력 : kws/ablation/results/stage*.json   (run_all.py 산출물)
출력 : kws/ablation/results/
  - accuracy_progression.png   stage 0→9 val_acc (mean±std) bar
  - loss_curves.png            stage별 val_loss 곡선 (best seed)
  - confusion_best.png         최고 정확도 stage 의 confusion matrix
  - summary_table.csv          stage × metric

사용:
  python3 -m kws.ablation.plot_results
"""

from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")


def load_results():
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "stage*.json"))):
        with open(p) as f:
            out.append(json.load(f))
    out.sort(key=lambda r: (r.get("stage") is None, r.get("stage")))
    return out


def plot_accuracy_progression(results):
    names = [r["name"].replace("stage", "S").split("_", 1)[-1] for r in results]
    means = [r["test_acc_mean"] for r in results]
    stds = [r["test_acc_std"] for r in results]
    x = np.arange(len(results))

    fig, ax = plt.subplots(figsize=(max(8, len(results) * 1.1), 5))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color="#4C8BF5",
                  edgecolor="black", linewidth=0.6)
    for xi, m, s in zip(x, means, stds):
        ax.text(xi, m + s + 0.01, f"{m*100:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("KWS ablation — test accuracy by stage (mean ± std over seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "accuracy_progression.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"  saved {out}")


def plot_loss_curves(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        hist = r["history_per_seed"][0]  # 첫 seed 대표
        ax.plot(hist["val_loss"], label=r["name"].split("_", 1)[-1], linewidth=1.3)
    ax.set_xlabel("epoch"); ax.set_ylabel("val loss")
    ax.set_title("Validation loss curves per stage (seed 0)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "loss_curves.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"  saved {out}")


def plot_confusion_best(results):
    best = max(results, key=lambda r: r["test_acc_mean"])
    conf = np.array(best["best_eval"]["confusion"], dtype=float)   # test set 기준
    labels = best["labels"]
    # 행 정규화 (recall)
    row_sum = conf.sum(axis=1, keepdims=True)
    norm = np.divide(conf, row_sum, out=np.zeros_like(conf), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (test) — {best['name']} "
                 f"(test acc {best['test_acc_mean']*100:.1f}%)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = int(conf[i, j])
            if v:
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "confusion_best.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"  saved {out}  (best stage: {best['name']})")


def write_summary(results):
    out = os.path.join(RESULTS_DIR, "summary_table.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "name", "val_acc_mean", "val_acc_std",
                    "n_params", "arch", "optimizer", "batch_norm", "augment"])
        for r in results:
            c = r["config"]
            w.writerow([r.get("stage"), r["name"],
                        f"{r['val_acc_mean']:.4f}", f"{r['val_acc_std']:.4f}",
                        r["n_params"], c.get("arch"), c.get("optimizer"),
                        c.get("batch_norm"), c.get("augment")])
    print(f"  saved {out}")


def main():
    results = load_results()
    if not results:
        print(f"[plot] {RESULTS_DIR} 에 결과 JSON 없음. run_all.py 먼저 실행.")
        return
    print(f"[plot] {len(results)} stage 시각화")
    plot_accuracy_progression(results)
    plot_loss_curves(results)
    plot_confusion_best(results)
    write_summary(results)
    print("[plot] 완료.")


if __name__ == "__main__":
    main()
