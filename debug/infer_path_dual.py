"""
경로 기반 추론 시각화 — 5점 polyline + intent 입력.

녹화된 페어 mp4 의 모든 프레임에서 학습된 dual path 모델로 5점 예측 →
좌(cam1) / 우(cam0) hstack 영상으로 저장.

모드:
  INTENT_MODE = "single"   현재 intent (INTENT) 로만 추론 → 한 가지 polyline
  INTENT_MODE = "compare"  L/S/R 모두 추론 → 3 polyline 색상별 (intent sensitivity 검증)

색상:
  녹색         = 예측 (single 모드) / S intent (compare 모드)
  파랑         = L intent (compare 모드)
  빨강         = R intent (compare 모드)
  노랑 X       = GT (annotation 있는 frame 만)
  주황 점선    = 가이드라인 (y=180/210/240/270/300)

설정은 아래 ==== 사용자 편집 영역 ==== 만 바꾸면 됨.

실행:
  $ python3 project/infer_path_dual.py
"""

import glob
import os
import re
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import cv2
import numpy as np
import torch
from PIL import Image


# ==================== 사용자 편집 영역 ====================

# 학습된 가중치
MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_path_resnet18_model.pth")

# 모드: "single" 또는 "compare"
INTENT_MODE = "compare"

# single 모드 시 사용할 intent ("L", "S", "R")
INTENT = "S"

# GT 라벨 파일들. 비우면 dataset/annotations/ 의 모든 annotation_dual_*.txt 자동 로드.
ANNOT_PATHS = sorted(glob.glob(
    os.path.join(PROJECT_DIR, "dataset", "annotations", "annotation_dual_*.txt")
))

# 추론할 비디오 페어 (둘 다 채우면 그 페어만; 비우면 VIDEO_DIR 자동 탐색).
CAM0_VIDEO = ""
CAM1_VIDEO = ""

VIDEO_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")

# 추출 시 사용한 SAMPLE_FPS (라벨 위치 계산용)
SAMPLE_FPS = 3

# 출력 파일명 prefix
OUTPUT_PREFIX = "path_overlay_resnet18"

# 자동 탐색 시 파일 크기 상위 N 페어만 처리. 0 이면 전체.
TOP_N_BY_SIZE = 1

# ==========================================================


PAIR_RE = re.compile(r"record_cam([01])_(.+?)\.mp4$")

# 색상 (BGR)
COLOR_S = (0, 255, 0)      # 녹색 — S intent
COLOR_L = (255, 100, 0)    # 파랑 — L intent
COLOR_R = (0, 80, 255)     # 빨강 — R intent
COLOR_GT = (0, 255, 255)   # 노랑 — GT
COLOR_GUIDE = (0, 165, 255)  # 주황 — 가이드라인

INTENT_COLORS = {0: COLOR_L, 1: COLOR_S, 2: COLOR_R}
INTENT_NAMES = ["L", "S", "R"]


def _resolve(p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(PROJECT_DIR, p))


def _derive_ts(cam0_path):
    name = os.path.basename(cam0_path)
    m = PAIR_RE.match(name)
    if m: return m.group(2)
    return os.path.splitext(name)[0]


# ---- 비디오 페어 ----

def find_pairs():
    if CAM0_VIDEO and CAM1_VIDEO:
        p0 = _resolve(CAM0_VIDEO); p1 = _resolve(CAM1_VIDEO)
        missing = [p for p in (p0, p1) if not os.path.exists(p)]
        if missing:
            print(f"[error] 지정한 비디오 없음: {missing}")
            return []
        return [(_derive_ts(p0), p0, p1)]

    ts_map = {}
    for path in sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))):
        name = os.path.basename(path)
        if "_overlay" in name or "path_overlay" in name:
            continue
        m = PAIR_RE.match(name)
        if not m: continue
        cam, ts = m.groups()
        ts_map.setdefault(ts, {})[cam] = path
    pairs = [
        (ts, d["0"], d["1"]) for ts, d in sorted(ts_map.items())
        if "0" in d and "1" in d
    ]
    if TOP_N_BY_SIZE and TOP_N_BY_SIZE > 0 and len(pairs) > TOP_N_BY_SIZE:
        scored = [(ts, p0, p1, os.path.getsize(p0) + os.path.getsize(p1))
                  for ts, p0, p1 in pairs]
        scored.sort(key=lambda x: -x[3])
        pairs = [(ts, p0, p1) for ts, p0, p1, _ in sorted(scored[:TOP_N_BY_SIZE])]
        print(f"TOP {TOP_N_BY_SIZE} (by size) 선택: {[ts for ts, *_ in pairs]}")
    return pairs


# ---- GT (새 5점+intent 포맷) ----

def load_gt():
    """반환: {(cam0_rel, cam1_rel, intent_str): (pts0, pts1)}
    pts0/pts1: [(x, y)]*5,  x<0 = invisible."""
    from models.dual_road_path_model import parse_annot_filename, parse_points, INTENTS
    gt = {}
    for ap in ANNOT_PATHS:
        if not ap or not os.path.exists(ap): continue
        parsed = parse_annot_filename(os.path.basename(ap))
        if not parsed: continue
        with open(ap) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 5: continue
                cam0, cam1, intent = parts[0], parts[1], parts[2]
                if intent not in INTENTS: continue
                p0 = parse_points(parts[3]); p1 = parse_points(parts[4])
                if p0 is None or p1 is None: continue
                gt[(cam0, cam1, intent)] = (p0, p1)
    return gt


# ---- 모델 ----

def load_model(device):
    from models.dual_road_path_model import (
        DualResNet18PathRegressor, TEST_TRANSFORMS, GUIDE_YS, ORIG_W,
    )
    model = DualResNet18PathRegressor(pretrained=False, freeze_backbone=False)
    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, TEST_TRANSFORMS, GUIDE_YS, ORIG_W


def preprocess(frame_bgr, transform, device):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return transform(pil).unsqueeze(0).to(device)


# ---- 시각화 ----

def draw_guidelines(frame, guide_ys):
    h, w = frame.shape[:2]
    for gy in guide_ys:
        if gy >= h: continue
        # 점선
        for x in range(0, w, 12):
            cv2.line(frame, (x, gy), (x + 6, gy), COLOR_GUIDE, 1)


def draw_path(frame, xs, guide_ys, color, label=None):
    """xs: list of 5 normalized x ∈ [-1, +1] 또는 픽셀 x.
    여기선 픽셀 x 라 가정."""
    h, w = frame.shape[:2]
    pts = []
    for x, y in zip(xs, guide_ys):
        if x < 0 or x >= w: continue
        pts.append((int(x), int(y)))
    if len(pts) >= 2:
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)],
                      isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, color, -1)
    if label and pts:
        cv2.putText(frame, label, (pts[0][0] + 6, pts[0][1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_gt(frame, pts, guide_ys):
    """GT 5점에 노란 X 마크. 단 invisible (x<0) 은 표시 X."""
    for (x, _y), gy in zip(pts, guide_ys):
        if x < 0: continue
        cv2.drawMarker(frame, (int(x), int(gy)), COLOR_GT,
                       markerType=cv2.MARKER_TILTED_CROSS,
                       markerSize=10, thickness=1)


# ---- 메인 처리 ----

def predict_for_intent(model, x0_in, x1_in, intent_idx, device, ORIG_W):
    """모델 → 10-d → cam0 5점 픽셀 x + cam1 5점 픽셀 x."""
    intent_t = torch.tensor([intent_idx], dtype=torch.long, device=device)
    pred = model(x0_in, x1_in, intent_t).cpu().numpy()[0]
    # 0-4: cam0 nx, 5-9: cam1 nx
    nx0 = pred[:5]
    nx1 = pred[5:10]
    px0 = [int(max(0, min(ORIG_W - 1, (nx + 1.0) * 0.5 * ORIG_W))) for nx in nx0]
    px1 = [int(max(0, min(ORIG_W - 1, (nx + 1.0) * 0.5 * ORIG_W))) for nx in nx1]
    return px0, px1


def process_pair(ts, cam0_path, cam1_path, model, transform, guide_ys, ORIG_W,
                 gt_dict, device):
    print(f"\n=== {ts} ===")
    print(f"  cam0: {cam0_path}")
    print(f"  cam1: {cam1_path}")

    cap0 = cv2.VideoCapture(cam0_path)
    cap1 = cv2.VideoCapture(cam1_path)
    if not (cap0.isOpened() and cap1.isOpened()):
        print("[skip] 열기 실패")
        cap0.release(); cap1.release()
        return

    fps = cap0.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N = min(int(cap0.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)))
    print(f"  frames={N}, fps={fps:.1f}, size={W}x{H}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_PREFIX}_{ts}.mp4")
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (W * 2, H),
    )

    step = max(1, round(fps / SAMPLE_FPS))
    infer_ms = []

    # compare 모드면 3 intent 모두 추론
    if INTENT_MODE == "compare":
        intents_to_run = [0, 1, 2]   # L, S, R
    else:
        intents_to_run = [{"L": 0, "S": 1, "R": 2}[INTENT]]

    gt_seen = 0
    with torch.no_grad():
        idx = 0
        while True:
            ok0, f0 = cap0.read()
            ok1, f1 = cap1.read()
            if not (ok0 and ok1): break

            t0 = time.perf_counter()
            x0_in = preprocess(f0, transform, device)
            x1_in = preprocess(f1, transform, device)

            # 각 intent 별 예측
            preds_by_intent = {}
            for ii in intents_to_run:
                px0, px1 = predict_for_intent(
                    model, x0_in, x1_in, ii, device, ORIG_W,
                )
                preds_by_intent[ii] = (px0, px1)

            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms.append((time.perf_counter() - t0) * 1000)

            # ---- 시각화 ----
            draw_guidelines(f0, guide_ys)
            draw_guidelines(f1, guide_ys)

            # 모든 intent 의 polyline 그리기
            for ii, (px0, px1) in preds_by_intent.items():
                color = INTENT_COLORS[ii]
                label = INTENT_NAMES[ii] if INTENT_MODE == "compare" else None
                draw_path(f0, px0, guide_ys, color, label=label)
                draw_path(f1, px1, guide_ys, color, label=label)

            # GT 시각화 (라벨된 frame 만)
            if idx % step == 0:
                ext_idx = idx // step
                k0 = f"dual_{ts}/cam0/frame_{ext_idx:05d}.jpg"
                k1 = f"dual_{ts}/cam1/frame_{ext_idx:05d}.jpg"
                # 어느 intent 의 GT 가 있는지 모두 표시
                gt_intents_here = []
                for intent_str in ["L", "S", "R"]:
                    g = gt_dict.get((k0, k1, intent_str))
                    if g is not None:
                        gt_intents_here.append(intent_str)
                        pts0_gt, pts1_gt = g
                        draw_gt(f0, pts0_gt, guide_ys)
                        draw_gt(f1, pts1_gt, guide_ys)
                if gt_intents_here:
                    gt_seen += 1

            # 라벨 + 좌측/우측 카메라 표기
            cv2.putText(f1, "cam1 (left)", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(f0, "cam0 (right)", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # 합치고 상태 표시
            combined = np.hstack([f1, f0])
            avg_inf = float(np.mean(infer_ms[-30:])) if infer_ms else 0
            mode_str = (f"compare [L={INTENT_NAMES[0]} S={INTENT_NAMES[1]} R={INTENT_NAMES[2]}]"
                        if INTENT_MODE == "compare" else f"intent={INTENT}")
            status = f"[path] {mode_str}  frame {idx}/{N}  inf={avg_inf:5.1f}ms"
            cv2.putText(combined, status, (10, H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            writer.write(combined)
            idx += 1
            if idx % 60 == 0:
                print(f"  {idx}/{N}  inf avg={avg_inf:.1f}ms")

    cap0.release(); cap1.release(); writer.release()

    avg_ms = float(np.mean(infer_ms)) if infer_ms else 0
    size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    print(f"  -> {out_path}  ({size/1024/1024:.1f} MB)")
    print(f"  processed {idx} frames, GT shown on {gt_seen} frames")
    if avg_ms > 0:
        print(f"  inference avg {avg_ms:.1f} ms  ({1000/avg_ms:.1f} FPS)")


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[error] 모델 파일 없음: {MODEL_PATH}")
        print(f"  학습 끝났는지 확인. train_path_dual_resnet.py 가 생성하는 경로:")
        print(f"  road_following_path_resnet18_model.pth")
        return

    pairs = find_pairs()
    if not pairs:
        print(f"페어 mp4 없음. {VIDEO_DIR} 확인.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"모델: {MODEL_PATH}")
    print(f"모드: {INTENT_MODE}" +
          (f"  (intent={INTENT})" if INTENT_MODE == "single" else ""))

    model, transform, guide_ys, ORIG_W = load_model(device)
    gt = load_gt()
    print(f"GT 라벨: {len(gt)} entries (annotation_dual_*.txt 통합)")
    print(f"대상 페어: {len(pairs)}")

    for ts, p0, p1 in pairs:
        process_pair(ts, p0, p1, model, transform, guide_ys, ORIG_W, gt, device)


if __name__ == "__main__":
    main()
