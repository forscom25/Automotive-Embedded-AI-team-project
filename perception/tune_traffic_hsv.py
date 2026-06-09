"""
신호등 HSV 인터랙티브 튜너.

trackbar 로 RED_RANGES / GREEN_RANGE 를 조정하고, 결과를 ready-to-paste
파이썬 코드로 출력. 그대로 traffic_light_hsv.py 에 붙여넣으면 됨.

사용:
  # CSI 카메라 라이브 (신호등 비추면서 튜닝)
  $ python3 project/perception/tune_traffic_hsv.py --cam 0

  # 저장된 이미지로
  $ python3 project/perception/tune_traffic_hsv.py --image red_light.jpg

  # 라이브 도중 현재 프레임을 파일로 스냅
  $ python3 project/perception/tune_traffic_hsv.py --cam 0 --snap-key s
    (창에서 'g' 누르면 snap_*.jpg 로 저장)

키:
  p   현재 범위를 콘솔에 ready-to-paste 코드로 출력
  g   현재 프레임 저장 (snap_<ts>.jpg)
  c   현재 마우스 위치 ROI 만 보기 토글  (마우스 드래그로 박스 선택)
  q   종료

화면: 좌=원본, 중=빨강 마스크, 우=초록 마스크.
좌상단에 R/G 픽셀 비율과 ROI 안 평균 HSV 가 표시됨.
"""

import argparse
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import cv2
import numpy as np


WIN = "traffic_hsv_tuner"
CTRL = "hsv_params"

# 시작 기본값 — traffic_light_hsv.py 와 동일하게 시작.
DEFAULTS = {
    "R_H1": 10, "R_H2": 160, "R_S_min": 90, "R_V_min": 80,
    "G_H_lo": 40, "G_H_hi": 90, "G_S_min": 60, "G_V_min": 60,
    "min_ratio_x1000": 20,    # MIN_PIXEL_RATIO * 1000  (0.020)
    "dom_ratio_x10": 15,      # DOMINANCE_RATIO * 10    (1.5)
}


# ROI 선택용 마우스 상태
roi = {"x1": None, "y1": None, "x2": None, "y2": None, "dragging": False,
       "active": False}


def on_mouse(event, x, y, flags, param):
    if not roi["active"]:
        return
    # vis 가 [원본 | red_mask | green_mask] 가로 결합. 원본은 width 의 1/3.
    w = param["frame_w"]
    if x < 0 or x >= w:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        roi["x1"], roi["y1"] = x, y
        roi["x2"], roi["y2"] = x, y
        roi["dragging"] = True
    elif event == cv2.EVENT_MOUSEMOVE and roi["dragging"]:
        roi["x2"], roi["y2"] = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        roi["x2"], roi["y2"] = x, y
        roi["dragging"] = False


def add_trackbars():
    cv2.createTrackbar("R_H1 (low band hi)", CTRL, DEFAULTS["R_H1"], 40, lambda *_: None)
    cv2.createTrackbar("R_H2 (high band lo)", CTRL, DEFAULTS["R_H2"], 179, lambda *_: None)
    cv2.createTrackbar("R_S_min", CTRL, DEFAULTS["R_S_min"], 255, lambda *_: None)
    cv2.createTrackbar("R_V_min", CTRL, DEFAULTS["R_V_min"], 255, lambda *_: None)
    cv2.createTrackbar("G_H_lo", CTRL, DEFAULTS["G_H_lo"], 179, lambda *_: None)
    cv2.createTrackbar("G_H_hi", CTRL, DEFAULTS["G_H_hi"], 179, lambda *_: None)
    cv2.createTrackbar("G_S_min", CTRL, DEFAULTS["G_S_min"], 255, lambda *_: None)
    cv2.createTrackbar("G_V_min", CTRL, DEFAULTS["G_V_min"], 255, lambda *_: None)
    cv2.createTrackbar("min_ratio x1000", CTRL,
                       DEFAULTS["min_ratio_x1000"], 200, lambda *_: None)
    cv2.createTrackbar("dom_ratio x10", CTRL,
                       DEFAULTS["dom_ratio_x10"], 50, lambda *_: None)


def get_params():
    return {
        "RH1": cv2.getTrackbarPos("R_H1 (low band hi)", CTRL),
        "RH2": cv2.getTrackbarPos("R_H2 (high band lo)", CTRL),
        "RS":  cv2.getTrackbarPos("R_S_min", CTRL),
        "RV":  cv2.getTrackbarPos("R_V_min", CTRL),
        "GHl": cv2.getTrackbarPos("G_H_lo", CTRL),
        "GHh": cv2.getTrackbarPos("G_H_hi", CTRL),
        "GS":  cv2.getTrackbarPos("G_S_min", CTRL),
        "GV":  cv2.getTrackbarPos("G_V_min", CTRL),
        "MR":  cv2.getTrackbarPos("min_ratio x1000", CTRL) / 1000.0,
        "DR":  cv2.getTrackbarPos("dom_ratio x10", CTRL) / 10.0,
    }


def compute_masks(bgr, p):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    rh1, rh2 = p["RH1"], p["RH2"]
    rs, rv = p["RS"], p["RV"]
    m1 = cv2.inRange(hsv, np.array([0, rs, rv], np.uint8),
                          np.array([rh1, 255, 255], np.uint8))
    m2 = cv2.inRange(hsv, np.array([rh2, rs, rv], np.uint8),
                          np.array([179, 255, 255], np.uint8))
    red_mask = cv2.bitwise_or(m1, m2)
    green_mask = cv2.inRange(
        hsv,
        np.array([p["GHl"], p["GS"], p["GV"]], np.uint8),
        np.array([p["GHh"], 255, 255], np.uint8),
    )
    return hsv, red_mask, green_mask


def render(bgr, p):
    hsv, red_mask, green_mask = compute_masks(bgr, p)
    red_vis = cv2.bitwise_and(bgr, bgr, mask=red_mask)
    green_vis = cv2.bitwise_and(bgr, bgr, mask=green_mask)
    h, w = bgr.shape[:2]

    # ROI 가 활성 + 유효하면 그 영역만 통계
    rx1 = ry1 = rx2 = ry2 = None
    if roi["active"] and roi["x1"] is not None:
        rx1 = max(0, min(w - 1, min(roi["x1"], roi["x2"])))
        ry1 = max(0, min(h - 1, min(roi["y1"], roi["y2"])))
        rx2 = max(0, min(w, max(roi["x1"], roi["x2"])))
        ry2 = max(0, min(h, max(roi["y1"], roi["y2"])))
        if rx2 - rx1 < 2 or ry2 - ry1 < 2:
            rx1 = None

    if rx1 is not None:
        sub_hsv = hsv[ry1:ry2, rx1:rx2]
        sub_red = red_mask[ry1:ry2, rx1:rx2]
        sub_green = green_mask[ry1:ry2, rx1:rx2]
        total = max(1, sub_hsv.shape[0] * sub_hsv.shape[1])
        rr = cv2.countNonZero(sub_red) / total
        gr = cv2.countNonZero(sub_green) / total
        mh, ms, mv = sub_hsv.reshape(-1, 3).mean(axis=0)
        # 박스 그리기
        for canvas in (bgr, red_vis, green_vis):
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (255, 255, 0), 1)
        roi_label = f"  ROI  meanHSV=({mh:4.0f},{ms:4.0f},{mv:4.0f})"
    else:
        total = max(1, h * w)
        rr = cv2.countNonZero(red_mask) / total
        gr = cv2.countNonZero(green_mask) / total
        roi_label = ""

    # 분류 시뮬
    if rr < p["MR"] and gr < p["MR"]:
        cls = "unknown"
    elif rr >= p["DR"] * max(1e-6, gr):
        cls = "red"
    elif gr >= p["DR"] * max(1e-6, rr):
        cls = "green"
    else:
        cls = "unknown"

    label = f"R={rr:.3f}  G={gr:.3f}  -> {cls}{roi_label}"

    combined = np.hstack([bgr, red_vis, green_vis])
    cv2.putText(combined, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA)
    for i, name in enumerate(["original", "red mask", "green mask"]):
        cv2.putText(combined, name, (i * w + 8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return combined, w


def print_ranges(p):
    print()
    print("# === 아래를 project/traffic_light_hsv.py 의 동일 변수에 붙여넣으세요 ===")
    print(f"RED_RANGES = (")
    print(f"    ((0, {p['RS']}, {p['RV']}), ({p['RH1']}, 255, 255)),")
    print(f"    (({p['RH2']}, {p['RS']}, {p['RV']}), (179, 255, 255)),")
    print(f")")
    print(f"GREEN_RANGE = (({p['GHl']}, {p['GS']}, {p['GV']}), "
          f"({p['GHh']}, 255, 255))")
    print(f"MIN_PIXEL_RATIO = {p['MR']:.3f}")
    print(f"DOMINANCE_RATIO = {p['DR']:.2f}")
    print("# =========================================================")
    print()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=None, help="저장된 이미지 경로")
    p.add_argument("--cam", type=int, default=None, help="CSI 카메라 device")
    return p.parse_args()


def main():
    args = parse_args()

    static_frame = None
    cam = None

    if args.image:
        static_frame = cv2.imread(args.image)
        if static_frame is None:
            print(f"이미지 로드 실패: {args.image}")
            return
    elif args.cam is not None:
        from jetcam.csi_camera import CSICamera
        cam = CSICamera(
            capture_device=args.cam,
            capture_width=1280, capture_height=720,
            downsample=2, capture_fps=30,
        )
        first = cam.read()
        if first is None:
            print(f"[cam{args.cam}] 첫 프레임 None")
            return
    else:
        print("--image 또는 --cam 중 하나 필요")
        return

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL, 600, 380)
    add_trackbars()

    mouse_param = {"frame_w": 0}
    cv2.setMouseCallback(WIN, on_mouse, mouse_param)

    print("키: p=범위 출력, g=프레임 저장, c=ROI 모드 토글, q=종료")
    print("ROI 모드에서 원본 영역(가장 왼쪽 패널)을 드래그하면 그 안의 비율/평균 HSV 로 판단.")

    try:
        while True:
            if static_frame is not None:
                bgr = static_frame
            else:
                rgb = cam.read()
                if rgb is None:
                    continue
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            p = get_params()
            vis, frame_w = render(bgr, p)
            mouse_param["frame_w"] = frame_w
            cv2.imshow(WIN, vis)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                print_ranges(p)
            elif key == ord('g'):
                fname = f"snap_{int(time.time())}.jpg"
                cv2.imwrite(fname, bgr)
                print(f"[snap] saved {fname}")
            elif key == ord('c'):
                roi["active"] = not roi["active"]
                print(f"[roi] {'on — 원본 영역 드래그' if roi['active'] else 'off'}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
