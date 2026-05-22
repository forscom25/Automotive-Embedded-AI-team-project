"""
Dual-input road following 추론 오버레이.

녹화된 페어 mp4 의 모든 프레임에서 학습된 dual 모델로 (x0,y0,x1,y1) 예측 →
좌(cam1) / 우(cam0) hstack 영상으로 저장. GT 가 있는 프레임에는 정답도 함께 표시.

색상:
  녹색       = 예측 (predicted road center)
  노랑       = GT (annotated road center, 라벨 있는 프레임만)
  녹색 선    = 화면 하단 중앙 -> 예측 점 (조향 방향 시각화)

설정은 아래 ==== 사용자 편집 영역 ==== 만 바꾸면 됨.

실행:
  $ python3 project/infer_road_following_dual.py
"""

import collections
import glob
import os
import re
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import cv2
import numpy as np
import torch
from PIL import Image


# ==================== 사용자 편집 영역 ====================

# 모델 종류: "resnet18" 또는 "alexnet"
MODEL_KIND = "resnet18"

# 학습된 가중치 파일
MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_dual_resnet18_model.pth")

# GT 라벨 파일들. 비우면 dataset/annotations/ 의 모든 annotation_dual_*.txt 자동 로드.
# 특정 파일들만 보고 싶으면 직접 path 리스트 지정.
ANNOT_PATHS = sorted(glob.glob(
    os.path.join(PROJECT_DIR, "dataset", "annotations", "annotation_dual_*.txt")
))

# 추론할 비디오 페어 (둘 다 채우면 그 페어만; 둘 다 비우면 VIDEO_DIR 자동 탐색).
# 절대경로 / PROJECT_DIR 기준 상대경로 둘 다 OK.
CAM0_VIDEO = ""   # 예: "dataset/videos/record_cam0_20260515-163830.mp4"
CAM1_VIDEO = ""   # 예: "dataset/videos/record_cam1_20260515-163830.mp4"

# 비디오 자동 탐색용 (CAM0/CAM1 미지정 시 사용)
VIDEO_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")

# 오버레이 영상 저장 폴더
OUTPUT_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")

# extract_frames_dual.py 의 SAMPLE_FPS 와 동일하게 (라벨된 프레임 위치 계산용)
SAMPLE_FPS = 5

# 출력 파일명 prefix (모델 구분용). 결과: <PREFIX>_<ts>.mp4
OUTPUT_PREFIX = "dual_overlay_resnet18"

# 시각화 trail (이전 N 프레임의 예측점을 선으로 연결해서 표시)
TRAIL_LENGTH = 30           # 보존할 과거 프레임 수 (0 이면 trail 비활성)
TRAIL_COLOR = (0, 200, 255) # BGR — 주황빛 (현재 마커의 녹색과 구분)

# 자동 탐색 모드일 때 파일 크기 합산 기준 상위 N 페어만 처리. 0 이면 전체.
TOP_N_BY_SIZE = 3

# ==========================================================


PAIR_RE = re.compile(r"record_cam([01])_(.+?)\.mp4$")


# ---- 헬퍼 ----

def _resolve(p):
    """상대경로면 PROJECT_DIR 기준 절대경로로."""
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(PROJECT_DIR, p))


def _derive_ts(cam0_path):
    """cam0 파일명에서 timestamp 추출. 못 찾으면 파일명(확장자 제외)."""
    name = os.path.basename(cam0_path)
    m = PAIR_RE.match(name)
    if m:
        return m.group(2)
    return os.path.splitext(name)[0]


# ---- 비디오 페어 / GT ----

def find_pairs():
    """비디오 페어 목록 반환. CAM0_VIDEO/CAM1_VIDEO 지정 시 그 페어만."""
    if CAM0_VIDEO and CAM1_VIDEO:
        p0 = _resolve(CAM0_VIDEO)
        p1 = _resolve(CAM1_VIDEO)
        missing = [p for p in (p0, p1) if not os.path.exists(p)]
        if missing:
            print(f"[error] 지정한 비디오를 찾을 수 없음: {missing}")
            return []
        return [(_derive_ts(p0), p0, p1)]

    ts_map = {}
    for path in sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))):
        name = os.path.basename(path)
        if "_overlay" in name:
            continue
        m = PAIR_RE.match(name)
        if not m:
            continue
        cam, ts = m.groups()
        ts_map.setdefault(ts, {})[cam] = path
    pairs = [
        (ts, d["0"], d["1"]) for ts, d in sorted(ts_map.items())
        if "0" in d and "1" in d
    ]
    if TOP_N_BY_SIZE and TOP_N_BY_SIZE > 0 and len(pairs) > TOP_N_BY_SIZE:
        # cam0 + cam1 파일 크기 합산 내림차순 → 상위 N 선택, 원래 timestamp 순으로 재정렬
        scored = [
            (ts, p0, p1, os.path.getsize(p0) + os.path.getsize(p1))
            for ts, p0, p1 in pairs
        ]
        scored.sort(key=lambda x: -x[3])
        pairs = [(ts, p0, p1) for ts, p0, p1, _ in sorted(scored[:TOP_N_BY_SIZE])]
        print(f"TOP {TOP_N_BY_SIZE} (by size) 선택: {[ts for ts, *_ in pairs]}")
    return pairs


def load_gt_dict():
    """ANNOT_PATHS 의 모든 annotation 을 합쳐 {(cam0_rel, cam1_rel): (x0,y0,x1,y1)} 반환."""
    gt = {}
    for ap in ANNOT_PATHS:
        if not ap or not os.path.exists(ap):
            continue
        with open(ap) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 6:
                    continue
                try:
                    x0, y0, x1, y1 = map(int, parts[2:])
                    gt[(parts[0], parts[1])] = (x0, y0, x1, y1)
                except ValueError:
                    pass
    return gt


# ---- 모델 ----

def load_model(device):
    """MODEL_KIND 에 따라 모델 클래스 + transform 선택, 가중치 로드."""
    if MODEL_KIND == "resnet18":
        from models.legacy.dual_road_model_resnet import (
            DualResNet18Regressor, TEST_TRANSFORMS, denormalize_xy,
        )
        model = DualResNet18Regressor(pretrained=False, freeze_backbone=False)
    elif MODEL_KIND == "alexnet":
        from models.legacy.dual_road_model import (
            DualAlexNetRegressor, TEST_TRANSFORMS, denormalize_xy,
        )
        model = DualAlexNetRegressor(pretrained=False, freeze_backbone=False)
    else:
        raise ValueError(f"알 수 없는 MODEL_KIND: {MODEL_KIND!r} (resnet18 / alexnet 만 지원)")

    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, TEST_TRANSFORMS, denormalize_xy


# ---- 전처리 / 그리기 ----

def preprocess(frame_bgr, transform, device):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    t = transform(pil)
    return t.unsqueeze(0).to(device)


def draw_pred_marker(frame, x, y, w, h):
    cv2.circle(frame, (x, y), 12, (0, 255, 0), 2)
    cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
    cv2.line(frame, (w // 2, h - 1), (x, y), (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"pred ({x},{y})", (x + 14, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)


def draw_gt_marker(frame, x, y):
    cv2.drawMarker(frame, (x, y), (0, 255, 255),
                   markerType=cv2.MARKER_TILTED_CROSS,
                   markerSize=20, thickness=2)
    cv2.putText(frame, f"GT ({x},{y})", (x + 14, y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)


def draw_trail(frame, points):
    """과거 예측점들을 선으로 연결해 trail 표시. 오래된 점일수록 어두운 색.
    points: deque of (x, y) 튜플. 최신이 마지막."""
    n = len(points)
    if n < 2:
        return
    pts = list(points)
    # 폴리라인 그리기 (오래된 segment 부터 어둡게)
    for i in range(1, n):
        intensity = i / n   # 0~1, 최신일수록 1
        color = tuple(int(c * intensity) for c in TRAIL_COLOR)
        cv2.line(frame, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)
    # 각 점에 작은 동그라미
    for i, p in enumerate(pts):
        intensity = (i + 1) / n
        color = tuple(int(c * intensity) for c in TRAIL_COLOR)
        cv2.circle(frame, p, 2, color, -1)


# ---- 메인 루프 ----

def process_pair(ts, cam0_path, cam1_path, model, transform, denormalize_xy,
                 gt, device):
    print(f"\n=== {ts} ===")
    print(f"  cam0: {cam0_path}")
    print(f"  cam1: {cam1_path}")

    cap0 = cv2.VideoCapture(cam0_path)
    cap1 = cv2.VideoCapture(cam1_path)
    if not (cap0.isOpened() and cap1.isOpened()):
        print("[skip] 비디오 열기 실패")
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
    err_x_acc = []
    err_y_acc = []
    infer_ms = []
    gt_seen = 0
    # 카메라별 trail (TRAIL_LENGTH=0 이면 사실상 비활성)
    trail0 = collections.deque(maxlen=max(TRAIL_LENGTH, 1))
    trail1 = collections.deque(maxlen=max(TRAIL_LENGTH, 1))

    with torch.no_grad():
        idx = 0
        while True:
            ok0, f0 = cap0.read()
            ok1, f1 = cap1.read()
            if not (ok0 and ok1):
                break

            t0 = time.perf_counter()
            x0_in = preprocess(f0, transform, device)
            x1_in = preprocess(f1, transform, device)
            pred = model(x0_in, x1_in)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms.append((time.perf_counter() - t0) * 1000)

            nx0, ny0, nx1, ny1 = pred.cpu().numpy()[0].tolist()
            px0, py0 = denormalize_xy(nx0, ny0, W, H)
            px1, py1 = denormalize_xy(nx1, ny1, W, H)

            # trail 에 현재 점 추가 후 먼저 그림 (현재 마커가 위에 오도록)
            trail0.append((px0, py0))
            trail1.append((px1, py1))
            if TRAIL_LENGTH > 0:
                draw_trail(f0, trail0)
                draw_trail(f1, trail1)

            draw_pred_marker(f0, px0, py0, W, H)
            draw_pred_marker(f1, px1, py1, W, H)

            # GT (라벨된 프레임 위치에만 존재)
            if idx % step == 0:
                ext = idx // step
                k0 = f"dual_{ts}/cam0/frame_{ext:05d}.jpg"
                k1 = f"dual_{ts}/cam1/frame_{ext:05d}.jpg"
                g = gt.get((k0, k1))
                if g is not None:
                    gx0, gy0, gx1, gy1 = g
                    draw_gt_marker(f0, gx0, gy0)
                    draw_gt_marker(f1, gx1, gy1)
                    err_x_acc.append(abs(px0 - gx0))
                    err_x_acc.append(abs(px1 - gx1))
                    err_y_acc.append(abs(py0 - gy0))
                    err_y_acc.append(abs(py1 - gy1))
                    gt_seen += 1

            cv2.putText(f1, "cam1 (left)", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(f0, "cam0 (right)", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            combined = np.hstack([f1, f0])
            avg_inf = float(np.mean(infer_ms[-30:])) if infer_ms else 0
            status = f"[{MODEL_KIND}] frame {idx}/{N}  inf={avg_inf:5.1f}ms"
            if err_x_acc:
                status += f"  GT err: x={np.mean(err_x_acc):4.1f}px y={np.mean(err_y_acc):4.1f}px"
            cv2.putText(combined, status, (10, H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            writer.write(combined)
            idx += 1
            if idx % 60 == 0:
                print(f"  {idx}/{N}  inf avg={avg_inf:.1f}ms")

    cap0.release()
    cap1.release()
    writer.release()

    avg_ms = float(np.mean(infer_ms)) if infer_ms else 0
    size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    print(f"  -> {out_path}  ({size/1024/1024:.1f} MB)")
    print(f"  processed {idx} frames, GT shown on {gt_seen} frames")
    if avg_ms > 0:
        print(f"  inference avg {avg_ms:.1f} ms  ({1000/avg_ms:.1f} FPS)")
    if err_x_acc:
        print(f"  GT err: x mean={np.mean(err_x_acc):.1f}px max={np.max(err_x_acc):.0f}px, "
              f"y mean={np.mean(err_y_acc):.1f}px max={np.max(err_y_acc):.0f}px")


def main():
    pairs = find_pairs()
    if not pairs:
        if CAM0_VIDEO and CAM1_VIDEO:
            print("CAM0_VIDEO/CAM1_VIDEO 경로를 확인하세요.")
        else:
            print(f"페어 mp4 없음. {VIDEO_DIR} 안에 record_cam0_*.mp4 + record_cam1_*.mp4 쌍이 있어야 함.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"모델: {MODEL_KIND}  | {MODEL_PATH}")
    print(f"GT annotations: {len(ANNOT_PATHS)} 파일")
    if not os.path.exists(MODEL_PATH):
        print(f"[error] 모델 파일 없음: {MODEL_PATH}")
        return

    model, transform, denormalize_xy = load_model(device)
    gt = load_gt_dict()
    print(f"GT 라벨 로드: {len(gt)} (해당 프레임에만 표시)")

    mode = "explicit" if (CAM0_VIDEO and CAM1_VIDEO) else "auto-discover"
    print(f"모드: {mode} | 대상 페어: {len(pairs)}")

    for ts, cam0_path, cam1_path in pairs:
        process_pair(ts, cam0_path, cam1_path, model, transform, denormalize_xy,
                     gt, device)


if __name__ == "__main__":
    main()
