"""
diagnose_offline.py — KWS 모델을 "깨끗한 held-out test 클립"으로 진단.

목적: 실시간(mic_test) 이전에 모델/데이터 자체의 약점을 분리해서 본다.
특히 left/right 혼동의 근본 원인이 (a) 음향 난이도인지 (b) 특정 화자
데이터 품질인지 (c) 단어 정렬(onset 위치) 문제인지를 데이터로 가른다.

학습과 100% 동일한 split 을 재현한다 (SPLIT_SEED=42, k=5, test_ratio=0.15)
→ 여기 test 셋 = 학습이 한 번도 안 본 클립 = 편향 없는 진단.

사용 (PROJECT_DIR = rover/project 에서):
  python3 -m debug.diagnose_offline                       # cv/stage7/stage9 비교
  python3 -m debug.diagnose_offline --models weights/kws_legacy_cv_final.pth
  python3 -m debug.diagnose_offline --focus left right     # 집중 분석 클래스쌍

리포트:
  1) 전체 test acc + confusion matrix
  2) 화자별(kim/park/seol) focus-쌍 정확도   ← 한 화자가 끌어내리는지
  3) 오분류된 focus 클립 목록 (파일/정답→예측/conf)  ← 직접 들어볼 대상
  4) 에너지 정렬 분석: 단어가 1.5s 창 어디에 있나 (onset/centroid)
     → 정렬이 들쭉날쭉하면 augment time-shift 가 변별 onset 을 날린 것
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import torch

from kws.audio_features import wav_to_logmel, N_SAMPLES, SAMPLE_RATE
from kws.model_kws import build_model
from kws.train_kws import KWSDataset, load_labels, VOICE_DIR
from kws.train_kws_cv import stratified_kfold_with_test, DEFAULT_K, TEST_RATIO

C_RESET = "\033[0m"; C_BOLD = "\033[1m"; C_DIM = "\033[2m"
C_RED = "\033[31m"; C_GREEN = "\033[32m"; C_YELLOW = "\033[33m"; C_CYAN = "\033[36m"

DEFAULT_MODELS = [
    "weights/kws_legacy_cv_final.pth",
    "weights/kws_legacy_stage7.pth",
    "weights/kws_legacy_stage9.pth",
]


def load_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    labels = ckpt["labels"]
    model = build_model(ckpt["cfg"], n_classes=len(labels))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, labels, ckpt["cfg"]


def speaker_of(path):
    """dataset/voice/<label>/<speaker>_NNN.wav → <speaker>."""
    base = os.path.basename(path)
    return base.split("_")[0] if "_" in base else "?"


def energy_alignment(w: np.ndarray):
    """1.5s 창 안에서 단어가 어디에 있나 (정렬 진단).

    반환:
      centroid : 에너지 무게중심 (0=창 시작, 1=창 끝)
      onset    : 누적에너지 5% 지점 (단어 시작 위치, 0~1)
      active   : 활성(>20% peak) 샘플 비율 (단어 길이 대략)
    """
    e = w.astype(np.float64) ** 2
    tot = e.sum()
    if tot <= 1e-12:
        return 0.5, 0.5, 0.0
    n = len(e)
    idx = np.arange(n)
    centroid = float((idx * e).sum() / tot / n)
    cum = np.cumsum(e) / tot
    onset = float(np.searchsorted(cum, 0.05) / n)
    active = float((e > 0.2 * e.max()).mean())
    return centroid, onset, active


@torch.no_grad()
def run_model(model, ds, test_idx, labels):
    """test 셋 추론 → 샘플별 (true, pred, conf)."""
    rows = []
    for i in test_idx:
        w = ds.waveforms[i]
        feat = wav_to_logmel(w, device="cpu")        # (1, n_mels, frames)
        x = feat.unsqueeze(0)                         # (1, 1, n_mels, frames)
        probs = torch.softmax(model(x), dim=-1)[0]
        conf, pred = float(probs.max()), int(probs.argmax())
        rows.append(dict(i=i, true=ds.targets[i], pred=pred, conf=conf,
                         path=ds.paths[i]))
    return rows


def short(labels):
    sh = {"pedestrian": "ped", "background": "bg"}
    return [sh.get(l, l) for l in labels]


def print_confusion(rows, labels):
    L = short(labels)
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for r in rows:
        cm[r["true"]][r["pred"]] += 1
    acc = sum(r["true"] == r["pred"] for r in rows) / max(1, len(rows))
    print(f"  test_acc = {C_BOLD}{acc:.3f}{C_RESET}  (n={len(rows)})")
    print("          " + "".join(f"{c:>6}" for c in L) + "   | acc   (행=정답, 열=예측)")
    for i in range(n):
        tot = cm[i].sum()
        a = cm[i][i] / tot if tot else 0.0
        col = C_RED if a < 0.8 else (C_YELLOW if a < 0.92 else C_GREEN)
        cells = "".join(
            (f"{C_DIM}{cm[i][j]:>6}{C_RESET}" if cm[i][j] == 0
             else (f"{C_GREEN}{cm[i][j]:>6}{C_RESET}" if i == j
                   else f"{C_RED}{cm[i][j]:>6}{C_RESET}"))
            for j in range(n))
        print(f"{L[i]:>7} {cells}   | {col}{a:.2f}{C_RESET} (n={tot})")
    return cm


def analyze(model_path, ds, test_idx, focus):
    print(f"\n{C_BOLD}{C_CYAN}{'='*68}{C_RESET}")
    print(f"{C_BOLD}{C_CYAN}# {os.path.basename(model_path)}{C_RESET}")
    print(f"{C_BOLD}{C_CYAN}{'='*68}{C_RESET}")
    model, labels, cfg = load_model(model_path)
    print(f"  arch={cfg.get('arch')}  params="
          f"{sum(p.numel() for p in model.parameters())/1e3:.1f}K")
    rows = run_model(model, ds, test_idx, labels)

    # 1) 전체 confusion
    print(f"\n{C_BOLD}[1] 전체 confusion{C_RESET}")
    print_confusion(rows, labels)

    # focus 쌍 인덱스
    fidx = [labels.index(f) for f in focus if f in labels]
    if len(fidx) < 2:
        return
    fa, fb = fidx[0], fidx[1]

    # 2) 화자별 focus 정확도
    print(f"\n{C_BOLD}[2] 화자별 정확도 — {focus[0]}/{focus[1]} "
          f"(한 화자가 끌어내리는지){C_RESET}")
    per = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # spk→cls→[correct,total]
    for r in rows:
        if r["true"] in (fa, fb):
            spk = speaker_of(r["path"])
            cell = per[spk][r["true"]]
            cell[1] += 1
            cell[0] += int(r["true"] == r["pred"])
    print(f"    {'speaker':>8} {focus[0]:>12} {focus[1]:>12}")
    for spk in sorted(per):
        def fmt(cls):
            c, t = per[spk][cls]
            if t == 0:
                return f"{'-':>12}"
            a = c / t
            col = C_RED if a < 0.8 else (C_YELLOW if a < 0.92 else C_GREEN)
            return f"{col}{c}/{t}={a:.2f}{C_RESET}"
        print(f"    {spk:>8} {fmt(fa):>12} {fmt(fb):>12}")

    # 3) 오분류 focus 클립 목록
    print(f"\n{C_BOLD}[3] 오분류된 {focus[0]}/{focus[1]} 클립 "
          f"(직접 들어볼 대상){C_RESET}")
    miss = [r for r in rows if r["true"] in (fa, fb) and r["true"] != r["pred"]]
    if not miss:
        print(f"    {C_GREEN}(없음 — 이 test 셋에선 focus 쌍 완벽){C_RESET}")
    for r in sorted(miss, key=lambda r: -r["conf"]):
        cen, ons, act = energy_alignment(ds.waveforms[r["i"]])
        rel = os.path.relpath(r["path"], PROJECT_DIR)
        print(f"    {C_RED}{labels[r['true']]:>5}→{labels[r['pred']]:<5}{C_RESET}"
              f" conf={r['conf']:.2f}  onset={ons:.2f} centroid={cen:.2f} act={act:.2f}"
              f"  {C_DIM}{rel}{C_RESET}")

    # 4) 정렬 분포 — focus 쌍 전체 (맞은 것 vs 틀린 것 비교)
    print(f"\n{C_BOLD}[4] 에너지 정렬 분포 — onset 위치(0=창앞, 1=창뒤){C_RESET}")
    print(f"    {C_DIM}augment time-shift 가 변별 onset 을 날렸다면 "
          f"틀린 클립의 onset 이 양 끝으로 치우침{C_RESET}")
    for cls in (fa, fb):
        ons_ok, ons_bad = [], []
        for r in rows:
            if r["true"] != cls:
                continue
            _, ons, _ = energy_alignment(ds.waveforms[r["i"]])
            (ons_ok if r["true"] == r["pred"] else ons_bad).append(ons)
        def stat(v):
            return (f"n={len(v):>2} onset μ={np.mean(v):.2f}±{np.std(v):.2f} "
                    f"[{min(v):.2f},{max(v):.2f}]") if v else "n=0"
        print(f"    {labels[cls]:>6}  맞음: {stat(ons_ok)}")
        print(f"    {'':>6}  틀림: {C_RED}{stat(ons_bad)}{C_RESET}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help="비교할 체크포인트 (PROJECT_DIR 기준 상대/절대)")
    ap.add_argument("--focus", nargs=2, default=["left", "right"],
                    help="집중 분석할 클래스 쌍")
    ap.add_argument("--voice-dir", default=VOICE_DIR)
    args = ap.parse_args()

    # labels = 어휘 (인덱스 순서). 데이터셋 1회 적재 → 모든 모델 공유.
    labels, _ = load_labels()
    print(f"{C_DIM}데이터 적재: {args.voice_dir}{C_RESET}")
    ds = KWSDataset(args.voice_dir, labels, augment=False)
    n_classes = len(labels)

    # 학습과 동일 split 재현 → 동일 held-out test 셋
    test_idx, _ = stratified_kfold_with_test(
        ds.targets, n_classes, k=DEFAULT_K, test_ratio=TEST_RATIO)
    print(f"{C_DIM}held-out test: {len(test_idx)} clips "
          f"(SPLIT_SEED 고정, 학습 미사용){C_RESET}")

    for m in args.models:
        path = m if os.path.isabs(m) else os.path.join(PROJECT_DIR, m)
        if not os.path.exists(path):
            print(f"{C_YELLOW}[skip] 모델 없음: {path}{C_RESET}")
            continue
        analyze(path, ds, test_idx, args.focus)


if __name__ == "__main__":
    main()
