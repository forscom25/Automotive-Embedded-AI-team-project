"""
run_all.py — Stage 0~9 ablation 전체 자동 실행.

각 stage config 를 순서대로 train_kws 로 학습하고 결과 JSON 을 모은다.
Colab(GPU) 에서 권장. Jetson 은 메모리 부족(OOM)으로 augment stage 가 죽음.

사용:
  python3 -m kws.ablation.run_all                  # stage0~9 전체
  python3 -m kws.ablation.run_all --stages 0 3 7   # 일부만
  python3 -m kws.ablation.run_all --epochs 30      # 빠른 시험

결과:
  kws/ablation/results/stageN_*.json   (stage별 상세)
  kws/ablation/results/summary.csv     (집계 표)
  weights/kws_model.pth                (최고 정확도 stage 의 best 모델)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KWS_DIR = os.path.dirname(SCRIPT_DIR)
PROJECT_DIR = os.path.dirname(KWS_DIR)
CONFIG_DIR = os.path.join(KWS_DIR, "configs")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")


def stage_configs(stages=None):
    """stage 번호 → config 경로 (정렬). stages=None 이면 전부."""
    out = []
    for p in sorted(glob.glob(os.path.join(CONFIG_DIR, "stage*.json"))):
        with open(p) as f:
            sid = json.load(f).get("stage")
        if stages is None or sid in stages:
            out.append((sid, p))
    return sorted(out, key=lambda x: (x[0] is None, x[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="*", default=None,
                    help="실행할 stage 번호 (생략 시 전체)")
    ap.add_argument("--epochs", type=int, default=None, help="epochs override")
    ap.add_argument("--voice-dir", default=None)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    configs = stage_configs(args.stages)
    print(f"[run_all] {len(configs)} stage 실행: "
          f"{[s for s, _ in configs]}")

    rows = []
    for sid, cfg_path in configs:
        name = os.path.splitext(os.path.basename(cfg_path))[0]
        result_path = os.path.join(RESULTS_DIR, f"{name}.json")
        cmd = [sys.executable, "-m", "kws.train_kws",
               "--config", cfg_path, "--result-out", result_path]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        if args.voice_dir:
            cmd += ["--voice-dir", args.voice_dir]
        print(f"\n{'='*60}\n[run_all] stage {sid}: {name}\n{'='*60}")
        subprocess.run(cmd, cwd=PROJECT_DIR, check=True)

        with open(result_path) as f:
            r = json.load(f)
        rows.append({
            "stage": r.get("stage"), "name": r["name"],
            "test_acc_mean": round(r["test_acc_mean"], 4),
            "test_acc_std": round(r["test_acc_std"], 4),
            "val_acc_mean": round(r["val_acc_mean"], 4),
            "n_params": r["n_params"],
            "arch": r["config"].get("arch"),
            "optimizer": r["config"].get("optimizer"),
            "batch_norm": r["config"].get("batch_norm"),
            "augment": r["config"].get("augment"),
        })

    # ---- summary.csv ----
    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print(f"\n{'='*60}\n[run_all] 완료. summary → {summary_path}\n{'='*60}")
    print(f"{'stage':<6}{'name':<22}{'test_acc':<16}{'params':<10}")
    for r in rows:
        print(f"{r['stage']!s:<6}{r['name']:<22}"
              f"{r['test_acc_mean']:.3f}±{r['test_acc_std']:.3f}    "
              f"{r['n_params']/1e3:.1f}K")


if __name__ == "__main__":
    main()
