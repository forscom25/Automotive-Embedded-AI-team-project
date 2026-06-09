"""
브라우저로 cam0/cam1 라이브 + 실시간 모델 추론 오버레이.

drive_web.py 의 WASD 조작 + 듀얼 카메라 스트리밍 위에
infer_road_following_dual.py 의 dual road-following 모델 추론 시각화를 얹은 것.

자율주행(P 컨트롤러) 은 drive_road_following_dual.py 쪽이고, 이 파일은
사람이 직접 운전하면서 모델 예측을 눈으로 확인하기 위한 디버그/시각화 도구.

브라우저 접속:  http://<jetson-ip>:8080/

표시:
  - cam1 (left) / cam0 (right) 라이브 영상
  - 녹색 원       = 현재 예측 중앙선
  - 녹색 보조선   = 화면 하단 중앙 → 예측 점 (조향 방향)
  - 주황 trail    = 과거 N 프레임 예측 점 (오래된 것일수록 어둡게)
  - 좌하단 텍스트 = 모델 이름 / inference ms

실행:
  $ python3 project/drive_road_following_dual_web.py
  종료: Ctrl+C
"""

import collections
import datetime
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
VIDEO_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)  # jetcam 임포트용

import cv2
import numpy as np
import torch
from PIL import Image
import serial
from jetcam.csi_camera import CSICamera

from control.steer_math import clip, compute_LR, WheelConfig


# ==================== 사용자 편집 영역 ====================

# 모델 (path-following: 5점 + intent 입력)
MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "rover_model_trained_0522_ver3.pth")

# 5점 중 어느 점을 메인 마커로 강조할지 (0=가장 멀리 y=180, 4=가장 가까이 y=300)
LOOKAHEAD_IDX = 4

# Intent 초기값 (브라우저에서 1/2/3 키 또는 버튼으로 변경)
DEFAULT_INTENT = "S"

# 캡처 / 스트리밍 (drive_web.py 동일)
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2
CAPTURE_FPS = 30
OUT_W = CAPTURE_WIDTH // DOWNSAMPLE   # 640
OUT_H = CAPTURE_HEIGHT // DOWNSAMPLE  # 360
JPEG_QUALITY = 55      # 화질 / 대역폭 균형 (원본 70 < 55 < 절감용 35)
# 스트리밍 전용 다운샘플 — 추론 입력 / 녹화는 원본(OUT_W×OUT_H)에 영향 없음.
# 1.0 = 원본, 0.75 = 480x270, 0.5 = 320x180. 대역폭 ≈ STREAM_SCALE^2 × JPEG_QUALITY 비례.
STREAM_SCALE = 0.75
STREAM_W = max(1, int(OUT_W * STREAM_SCALE))
STREAM_H = max(1, int(OUT_H * STREAM_SCALE))
PORT = 8080
OUT_FPS = 30           # 녹화 mp4 의 framerate (실제 캡처 FPS 와 일치시켜야 재생 속도 정상)

# rover (drive_web.py 동일)
ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200
INVERT_CONTROLS = True
MAX_STEER = 1.0
MAX_SPEED = 0.2           # JS 가 보내는 speed 의 한계 (W/S 가속 한계)
# 코너링 강도 (W+A / W+D 모드). 0 < CORNER_GAIN < 1.0 이면 양쪽 휠 같은 방향, 안쪽만 느림.
#   0.4~0.6 = 자연스러운 코너 (안쪽 휠도 회전 유지)
#   1.0     = 안쪽 휠 정지
#   >1.0    = 안쪽 휠 역회전 (제자리 선회 비슷, 자연스럽지 않음)
CORNER_GAIN = 0.85
# A/D 단독 (정지 중 회전) — pivot 모드. 양쪽 휠 반대 방향, |출력| ≤ WHEEL_MAX
PIVOT_SPEED = 0.35
PIVOT_DEADZONE = 0.05     # |speed| 이 이 이하면 pivot 모드 (정지 간주)
WHEEL_MAX = 0.35          # 휠 출력 절대 한계 (stall friction 임계 위 권장)
# 하드웨어 비대칭(휠 마운트 헐거움/타이어 마모) 으로 인한 직진 편향 보정.
# rover 액추에이터 프레임 (INVERT 적용 이후). 0.0 = 보정 없음.
# 직진할 때 끌리는 반대 방향으로 ±0.02 단위로 시작해 미세조정.
# 부호 양수/음수는 INVERT 와 합쳐서 실측으로 결정.
# 0526 모터 브라켓 교체로 재캘리브 필요. 일단 0 으로 두고 어느 쪽 편향인지 측정.
# 이전: -0.08
STEER_TRIM = 0.00
DEBUG_WHEELS = True       # 휠 명령 변화 시 콘솔에 L, R 출력
CONTROL_TIMEOUT_S = 0.5
SEND_PERIOD_S = 0.05

# 추론
INFER_DEVICE = "cuda"          # "cuda" | "cpu"
TRAIL_LENGTH = 30              # 0 이면 trail 비활성
TRAIL_COLOR = (0, 200, 255)    # BGR — 주황

# ---- YOLO 표지판 검출 (시각화) ----
YOLO_ENABLED = True
YOLO_WEIGHTS = os.path.join(PROJECT_DIR, "weights", "best.engine")
YOLO_IMGSZ = 640              # best.engine 은 빌드 시점 input size 고정 (TRT). 640 으로 빌드된 상태.
YOLO_CONF = 0.4
YOLO_IOU = 0.5
YOLO_ON_CAM0 = True            # cam0 (right) 에 YOLO 적용
YOLO_ON_CAM1 = True            # cam1 (left) 에 YOLO 적용 (둘 다면 latency ↑)
YOLO_CLASS_FILTER = None       # None = 모든 클래스, 또는 [0, 4, 5] 등 인덱스 리스트

# ==========================================================


_WHEEL_CFG = WheelConfig(
    max_speed=MAX_SPEED, max_steer=MAX_STEER, wheel_max=WHEEL_MAX,
    pivot_speed=PIVOT_SPEED, pivot_deadzone=PIVOT_DEADZONE,
    steer_trim=STEER_TRIM, corner_gain=CORNER_GAIN,
)


class RoverSerial:
    def __init__(self, port, baud):
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}")
            print("[rover] 모터 제어 비활성. 스트리밍/추론만 진행합니다.")
            self.ser = None
            self.ok = False

    def set_wheels(self, L, R):
        if not self.ok:
            return
        try:
            cmd = json.dumps({"T": 1, "L": L, "R": R}) + "\n"
            self.ser.write(cmd.encode())
        except Exception as e:
            print(f"[rover] write 실패, 비활성화: {e}")
            self.ok = False

    def close(self):
        if self.ser is None:
            return
        try:
            self.set_wheels(0.0, 0.0)
            time.sleep(0.05)
            self.ser.close()
        except Exception:
            pass


class State:
    """카메라 raw, 추론 결과, 오버레이 JPEG, 운전 제어를 모두 들고 있는 단일 상태."""

    def __init__(self):
        self.lock = threading.Lock()
        # 운전 제어
        self.target_steer = 0.0
        self.target_speed = 0.0
        self.last_control_time = 0.0
        # raw BGR (추론 입력) + seq 카운터 (새 프레임 감지용)
        self.latest_bgr = {0: None, 1: None}
        self.bgr_seq = {0: 0, 1: 0}
        # 오버레이가 그려진 JPEG (브라우저 스트림용)
        self.latest_overlay_jpeg = {0: None, 1: None}
        # 추론 결과
        self.pred = {0: None, 1: None}            # LOOKAHEAD 점 (trail 용)
        self.pts_pred = {0: None, 1: None}        # 5점 path 전체
        self.trail = {
            0: collections.deque(maxlen=max(TRAIL_LENGTH, 1)),
            1: collections.deque(maxlen=max(TRAIL_LENGTH, 1)),
        }
        self.infer_ms = 0.0
        # Intent (브라우저에서 토글)
        self.intent = DEFAULT_INTENT
        # 녹화 (YOLO 데이터 수집용 — raw BGR 만 저장, 오버레이 X)
        self.recording = False
        self.video_writer = {0: None, 1: None}
        self.video_path = {0: None, 1: None}
        self.frames_written = {0: 0, 1: 0}

    def update_control(self, steer, speed):
        if INVERT_CONTROLS:
            steer = -steer
            speed = -speed
        with self.lock:
            self.target_steer = clip(steer, MAX_STEER)
            self.target_speed = clip(speed, MAX_SPEED)
            self.last_control_time = time.time()

    def get_control(self):
        with self.lock:
            t = self.last_control_time
            s = self.target_steer
            v = self.target_speed
        if time.time() - t > CONTROL_TIMEOUT_S:
            return 0.0, 0.0
        return s, v

    def set_bgr(self, dev, bgr):
        with self.lock:
            self.latest_bgr[dev] = bgr
            self.bgr_seq[dev] += 1

    def get_bgr_pair(self):
        with self.lock:
            return (
                self.latest_bgr[0], self.latest_bgr[1],
                self.bgr_seq[0], self.bgr_seq[1],
            )

    def set_pred(self, pts0, pts1, lookahead0, lookahead1, infer_ms):
        """5점 path + LOOKAHEAD 점 동시 저장. trail 은 LOOKAHEAD 점 기준."""
        with self.lock:
            self.pts_pred[0] = pts0
            self.pts_pred[1] = pts1
            self.pred[0] = lookahead0
            self.pred[1] = lookahead1
            if lookahead0 is not None:
                self.trail[0].append(lookahead0)
            if lookahead1 is not None:
                self.trail[1].append(lookahead1)
            self.infer_ms = infer_ms

    def pts_snapshot(self, dev):
        with self.lock:
            return self.pts_pred[dev]

    def trail_snapshot(self, dev):
        with self.lock:
            return list(self.trail[dev])

    def set_intent(self, intent):
        if intent not in ("L", "S", "R"):
            return False
        with self.lock:
            self.intent = intent
            return True

    def get_intent(self):
        with self.lock:
            return self.intent

    def set_overlay_jpeg(self, dev, b):
        with self.lock:
            self.latest_overlay_jpeg[dev] = b

    def get_overlay_jpeg(self, dev):
        with self.lock:
            return self.latest_overlay_jpeg[dev]

    # ---- 녹화 (drive_web.py 동일 안전 패턴) ----

    def start_recording(self):
        """양쪽 카메라 동시 녹화 시작 (raw BGR, 오버레이 없음)."""
        with self.lock:
            if self.recording:
                return dict(self.video_path)
            os.makedirs(VIDEO_DIR, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            paths, writers = {}, {}
            for dev in (0, 1):
                p = os.path.join(VIDEO_DIR, f"record_cam{dev}_{ts}.mp4")
                w = cv2.VideoWriter(p, fourcc, OUT_FPS, (OUT_W, OUT_H))
                if not w.isOpened():
                    print(f"[record] VideoWriter 열기 실패: {p}")
                    for ww in writers.values():
                        try: ww.release()
                        except Exception: pass
                    return None
                paths[dev] = p
                writers[dev] = w
            self.video_writer = writers
            self.video_path = paths
            self.frames_written = {0: 0, 1: 0}
            self.recording = True
            for dev in (0, 1):
                print(f"[record] 시작 cam{dev}: {paths[dev]}")
            return dict(paths)

    def stop_recording(self):
        # writer.release() 도중 카메라 스레드 race 방지: 상태 swap 은 락 안,
        # release 는 락 밖. 카메라 스레드는 recording=False 보고 skip.
        with self.lock:
            if not self.recording:
                return None
            paths = dict(self.video_path)
            counts = dict(self.frames_written)
            self.recording = False
            writers_to_release = []
            for dev in (0, 1):
                if self.video_writer[dev] is not None:
                    writers_to_release.append(self.video_writer[dev])
                self.video_writer[dev] = None
                self.video_path[dev] = None
        for w in writers_to_release:
            try:
                w.release()
            except Exception:
                pass
        for dev in (0, 1):
            print(f"[record] 종료 cam{dev}: {paths[dev]} ({counts[dev]} frames)")
        return paths, counts

    def write_frame(self, dev_id, bgr):
        # write 와 release race 방지: 락 안에서 한 번에.
        with self.lock:
            if not self.recording or self.video_writer[dev_id] is None:
                return
            self.video_writer[dev_id].write(bgr)
            self.frames_written[dev_id] += 1


state = State()
rover = None


class CameraWorker(threading.Thread):
    """CSI 캡처만 담당. 추론/오버레이는 InferenceWorker 가 처리."""

    def __init__(self, state, device_id):
        super().__init__(daemon=True)
        self.state = state
        self.device_id = device_id
        self._stop = False
        self.cam = None
        self.dead = False

    def run(self):
        dev = self.device_id
        try:
            self.cam = CSICamera(
                capture_device=dev,
                capture_width=CAPTURE_WIDTH,
                capture_height=CAPTURE_HEIGHT,
                downsample=DOWNSAMPLE,
                capture_fps=CAPTURE_FPS,
            )
            frame = self.cam.read()
            if frame is None:
                raise RuntimeError("첫 프레임이 None")
            print(f"[cam{dev}] OK  shape={frame.shape}")
        except Exception as e:
            print(f"[cam{dev}] 열기 실패: {e}")
            self.dead = True
            return

        fails = 0
        while not self._stop:
            try:
                rgb = self.cam.read()
                if rgb is None:
                    fails += 1
                    if fails % 30 == 0:
                        print(f"[cam{dev}] read None #{fails}")
                    continue
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if (bgr.shape[1], bgr.shape[0]) != (OUT_W, OUT_H):
                    bgr = cv2.resize(bgr, (OUT_W, OUT_H))
                self.state.set_bgr(dev, bgr)
                # YOLO 데이터용 raw 프레임 저장. 오버레이 그려지기 전 시점.
                self.state.write_frame(dev, bgr)
                fails = 0
            except Exception as e:
                fails += 1
                if fails == 1 or fails % 30 == 0:
                    print(f"[cam{dev}] read 실패 #{fails}: {e}")
                time.sleep(0.01)

    def stop(self):
        self._stop = True


def load_model(device):
    from models.dual_road_path_model import (
        DualResNet18PathRegressor, TEST_TRANSFORMS, GUIDE_YS, ORIG_W,
    )
    model = DualResNet18PathRegressor(pretrained=False, freeze_backbone=False)
    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, TEST_TRANSFORMS, GUIDE_YS, ORIG_W


# YOLO 클래스별 색상 + 모델 로더
YOLO_CLASS_COLORS = {
    "car":         (60, 220, 220),   # 노랑
    "pedestrian":  (60, 220, 60),    # 초록
    "stop":        (60, 60, 240),    # 빨강
    "traffic":     (200, 100, 60),   # 파랑
    "turn_left":   (220, 80, 220),   # 자홍
    "turn_right":  (80, 180, 240),   # 청록-주황
}


def load_yolo():
    """YOLO 모델 로드. 실패 시 None 반환 (graceful fallback)."""
    if not YOLO_ENABLED:
        return None
    if not os.path.exists(YOLO_WEIGHTS):
        print(f"[yolo] 가중치 없음: {YOLO_WEIGHTS} — YOLO 비활성")
        return None
    try:
        from ultralytics import YOLO
        m = YOLO(YOLO_WEIGHTS)
        print(f"[yolo] 로드: {YOLO_WEIGHTS}  classes={m.names}")
        return m
    except Exception as e:
        print(f"[yolo] 로드 실패: {e} — YOLO 비활성")
        return None


def yolo_detect(model, bgr):
    """모델 + BGR frame → list of detections.
    각 detection: dict(name, conf, xyxy=(x1,y1,x2,y2))."""
    if model is None:
        return []
    results = model.predict(
        bgr, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, iou=YOLO_IOU,
        classes=YOLO_CLASS_FILTER, verbose=False,
    )
    r = results[0]
    boxes = r.boxes
    out = []
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        names = r.names
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            out.append({
                "name": names.get(int(k), str(k)),
                "conf": float(c),
                "xyxy": (int(x1), int(y1), int(x2), int(y2)),
            })
    return out


def draw_detections(frame, dets):
    """bbox + 클래스명 + conf 오버레이."""
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        color = YOLO_CLASS_COLORS.get(d["name"], (180, 180, 180))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{d['name']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        # label 배경
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1),
                      color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def preprocess(bgr, transform, device):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return transform(pil).unsqueeze(0).to(device)


def draw_path(frame, pts, lookahead_idx=None):
    """5점 polyline + 각 점 마커. lookahead_idx 점은 큰 원으로 강조."""
    if not pts: return
    np_pts = np.array([(int(x), int(y)) for x, y in pts], dtype=np.int32)
    cv2.polylines(frame, [np_pts], isClosed=False,
                  color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        if i == lookahead_idx:
            cv2.circle(frame, (int(x), int(y)), 9, (0, 255, 255), 2)
            cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
        else:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)


def draw_trail(frame, points):
    n = len(points)
    if n < 2:
        return
    pts = list(points)
    for i in range(1, n):
        intensity = i / n
        color = tuple(int(c * intensity) for c in TRAIL_COLOR)
        cv2.line(frame, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        intensity = (i + 1) / n
        color = tuple(int(c * intensity) for c in TRAIL_COLOR)
        cv2.circle(frame, p, 2, color, -1)


class InferenceWorker(threading.Thread):
    """raw BGR → 모델 forward → state.pred 갱신 + 양쪽 오버레이 JPEG 인코딩.

    카메라 스레드와 분리되어 있어서 추론이 늦어도 캡처는 계속 흘러감.
    같은 (s0, s1) 페어를 두 번 추론하지 않도록 seq 비교."""

    def __init__(self, state):
        super().__init__(daemon=True)
        self.state = state
        self._stop = False
        self.dead = False

    def run(self):
        want_cuda = (INFER_DEVICE == "cuda") and torch.cuda.is_available()
        device = torch.device("cuda" if want_cuda else "cpu")
        print(f"[infer] device: {device}")
        try:
            model, transform, guide_ys, orig_w = load_model(device)
            print(f"[infer] path-resnet18 모델 로드 완료")
        except Exception as e:
            print(f"[infer] 모델 로드 실패: {e}")
            self.dead = True
            return

        # YOLO 모델 (선택)
        yolo = load_yolo()

        intent_map = {"L": 0, "S": 1, "R": 2}

        # warm-up: 첫 추론 lazy compile 비용을 미리 지불
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            dummy_intent = torch.zeros(1, dtype=torch.long, device=device)
            for _ in range(3):
                _ = model(dummy, dummy, dummy_intent)
            if device.type == "cuda":
                torch.cuda.synchronize()
        # YOLO 도 warm-up (첫 호출이 매우 느림)
        if yolo is not None:
            try:
                dummy_bgr = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
                yolo_detect(yolo, dummy_bgr)
                print("[yolo] warm-up 완료")
            except Exception as e:
                print(f"[yolo] warm-up 실패: {e}")
        print("[infer] warm-up 완료")

        last0 = -1
        last1 = -1
        while not self._stop:
            f0, f1, s0, s1 = self.state.get_bgr_pair()
            if f0 is None or f1 is None or (s0 == last0 and s1 == last1):
                time.sleep(0.005)
                continue
            last0, last1 = s0, s1

            try:
                intent_str = self.state.get_intent()
                intent_idx = intent_map.get(intent_str, 1)
                intent_t = torch.tensor([intent_idx], dtype=torch.long, device=device)

                t_in = time.perf_counter()
                with torch.no_grad():
                    x0_in = preprocess(f0, transform, device)
                    x1_in = preprocess(f1, transform, device)
                    pred = model(x0_in, x1_in, intent_t)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                infer_ms = (time.perf_counter() - t_in) * 1000

                nx_all = pred.cpu().numpy()[0]   # (10,)
                nx0_arr = nx_all[:5].tolist()
                nx1_arr = nx_all[5:10].tolist()
                px0_arr = [int(max(0, min(OUT_W - 1, (nx + 1.0) * 0.5 * OUT_W)))
                           for nx in nx0_arr]
                px1_arr = [int(max(0, min(OUT_W - 1, (nx + 1.0) * 0.5 * OUT_W)))
                           for nx in nx1_arr]
                pts0 = list(zip(px0_arr, guide_ys))
                pts1 = list(zip(px1_arr, guide_ys))
                lookahead0 = pts0[LOOKAHEAD_IDX]
                lookahead1 = pts1[LOOKAHEAD_IDX]
                self.state.set_pred(pts0, pts1, lookahead0, lookahead1, infer_ms)

                # ---- YOLO 검출 (선택, cam0/cam1 각각) ----
                yolo_ms = 0.0
                dets0, dets1 = [], []
                if yolo is not None:
                    t_y = time.perf_counter()
                    if YOLO_ON_CAM0:
                        dets0 = yolo_detect(yolo, f0)
                    if YOLO_ON_CAM1:
                        dets1 = yolo_detect(yolo, f1)
                    yolo_ms = (time.perf_counter() - t_y) * 1000

                for dev, frame, pts, dets in (
                    (0, f0, pts0, dets0),
                    (1, f1, pts1, dets1),
                ):
                    f = frame.copy()
                    if TRAIL_LENGTH > 0:
                        draw_trail(f, self.state.trail_snapshot(dev))
                    # YOLO bbox 먼저
                    if dets:
                        draw_detections(f, dets)
                    # 5점 path + LOOKAHEAD 강조
                    draw_path(f, pts, lookahead_idx=LOOKAHEAD_IDX)
                    label = "cam0 (right)" if dev == 0 else "cam1 (left)"
                    cv2.putText(f, label, (10, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    yolo_str = f" yolo={yolo_ms:4.0f}ms n={len(dets)}" if yolo is not None else ""
                    cv2.putText(
                        f, f"[path] intent={intent_str} inf={infer_ms:5.1f}ms{yolo_str}",
                        (10, OUT_H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
                    )
                    # 스트리밍 전용 다운샘플 — 추론 입력 (frame 원본) / 녹화는 영향 없음.
                    # INTER_LINEAR 사용 (INTER_AREA 보다 빠르고 다운샘플 결과도 충분).
                    if STREAM_SCALE != 1.0:
                        f = cv2.resize(f, (STREAM_W, STREAM_H),
                                       interpolation=cv2.INTER_LINEAR)
                    ok, buf = cv2.imencode(
                        ".jpg", f,
                        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                    )
                    if ok:
                        self.state.set_overlay_jpeg(dev, buf.tobytes())
            except Exception as e:
                print(f"[infer] 실패: {e}")
                time.sleep(0.05)

    def stop(self):
        self._stop = True


class RoverWorker(threading.Thread):
    def __init__(self, state, rover):
        super().__init__(daemon=True)
        self.state = state
        self.rover = rover
        self._stop = False

    def run(self):
        last_LR = None
        while not self._stop:
            steer, speed = self.state.get_control()
            L, R = compute_LR(steer, speed, _WHEEL_CFG)
            self.rover.set_wheels(L, R)
            if DEBUG_WHEELS:
                # 동일 값 반복 spam 방지: 의미 있는 변화일 때만 출력
                cur = (round(L, 3), round(R, 3))
                if last_LR is None or cur != last_LR:
                    print(f"[wheels] steer={steer:+.2f} speed={speed:+.2f} "
                          f"-> L={L:+.3f} R={R:+.3f}")
                    last_LR = cur
            time.sleep(SEND_PERIOD_S)

    def stop(self):
        self._stop = True


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Road Following Live</title>
<style>
  body { background:#0f0f0f; color:#eee; font-family: monospace; margin:0; padding:8px; }
  h2 { margin: 4px 0 8px 0; font-weight: normal; }
  .cams { display: flex; gap: 8px; max-width: 1280px; }
  .camcol { flex: 1; min-width: 0; }
  .camlabel { font-size: 12px; color: #888; margin-bottom: 4px; }
  .cam { width: 100%; border: 1px solid #333; display:block; }
  #status { padding: 8px 10px; background: #1a1a1a; margin-top: 8px; font-size: 14px; }
  button { padding: 10px 20px; font-size: 14px; margin: 4px 4px 4px 0;
           background: #1f6feb; color: white; border: none; border-radius: 6px;
           cursor: pointer; }
  button.rec-on { background: #c43; }
  button.intent { background:#444; min-width:60px; }
  button.intent.active { background:#1f6feb; box-shadow: 0 0 0 2px #fff inset; }
  .keys { display: grid; grid-template-columns: repeat(3, 56px); gap: 4px; margin-top: 10px; }
  .key { padding: 14px 0; text-align: center; background: #1c1c1c; border-radius: 6px;
         user-select: none; font-size: 13px; }
  .key.active { background: #1f6feb; color: white; }
  .legend { font-size: 12px; color: #aaa; margin-top: 8px; line-height: 1.6em; }
  .help { font-size: 12px; color: #888; margin-top: 8px; }
  .swatch { display:inline-block; width: 12px; height: 12px; vertical-align: middle;
            margin-right: 4px; border-radius: 2px; }
</style></head>
<body>
<h2>Road Following Live <span style="color:#888;font-size:13px">(키 입력하려면 페이지를 한 번 클릭)</span></h2>
<div class="cams">
  <div class="camcol"><div class="camlabel">cam1 (left)</div><img class="cam" src="/stream1" alt="cam1" /></div>
  <div class="camcol"><div class="camlabel">cam0 (right)</div><img class="cam" src="/stream0" alt="cam0" /></div>
</div>
<div id="status">connecting...</div>
<div>
  <button id="recbtn" onclick="toggleRecord()">● Start Record</button>
  <button onclick="emergencyStop()">■ Emergency Stop</button>
</div>
<div style="margin-top:6px;">
  Intent (CNN path 분기 — 회전교차로 시):
  <button class="intent" id="int-L" onclick="setIntent('L')">[1] ← L</button>
  <button class="intent" id="int-S" onclick="setIntent('S')">[2] ↑ S</button>
  <button class="intent" id="int-R" onclick="setIntent('R')">[3] → R</button>
</div>
<div class="keys">
  <div></div><div class="key" id="key-w">W</div><div></div>
  <div class="key" id="key-a">A</div><div class="key" id="key-s">S</div><div class="key" id="key-d">D</div>
  <div></div><div class="key" id="key- ">SPACE</div><div></div>
</div>
<div class="legend">
  <span class="swatch" style="background:#00ff00"></span>예측 중앙선 (현재 프레임)
  &nbsp;&nbsp;<span class="swatch" style="background:#ffc800"></span>과거 예측 trail (오래된 것 = 어둡게)
</div>
<p class="help">
  W/S 또는 ↑/↓ = 전/후진 가속,  A/D 또는 ←/→ = 좌/우 조향,  SPACE = 즉시 정지<br>
  물리 키 위치 기준 입력 — 한/영 모드여도 동작. 0.5초 통신 끊기면 자동 정지.<br>
  사람이 운전하는 동안 모델이 어디를 도로 중심으로 보는지 동시에 표시됨.
</p>

<script>
const keys = new Set();
let steer = 0, speed = 0;

const STEP_SPEED = 0.02, STEP_STEER = 0.5;
const MAX_SPEED = 0.2,  MAX_STEER = 1.0;
const SPEED_DECAY = 0.955, STEER_DECAY = 0.72;
// A/D 단독 누름 시 강제되는 최소 전진 속도 (PIVOT_DEADZONE 보다 커야 차동 모드 진입)
const TURN_MIN_SPEED = 0.10;
// Q/E 피벗 시 steer 강제값 (compute_LR 피벗 모드는 speed≈0 + steer 사용)
const PIVOT_STEER_MAG = 1.0;

function updateKeyVis() {
  ['w','a','s','d',' '].forEach(k => {
    const el = document.getElementById('key-' + k);
    if (el) el.classList.toggle('active', keys.has(k));
  });
}

function normalizeKey(e) {
  switch (e.code) {
    case 'KeyW': case 'ArrowUp':    return 'w';
    case 'KeyS': case 'ArrowDown':  return 's';
    case 'KeyA': case 'ArrowLeft':  return 'a';
    case 'KeyD': case 'ArrowRight': return 'd';
    case 'KeyQ':                    return 'q';   // CCW 피벗
    case 'KeyE':                    return 'e';   // CW 피벗
    case 'Space':                   return ' ';
  }
  return null;
}

document.addEventListener('keydown', e => {
  // Intent 단축키 (Digit1/2/3 = L/S/R)
  if (e.code === 'Digit1') { setIntent('L'); e.preventDefault(); return; }
  if (e.code === 'Digit2') { setIntent('S'); e.preventDefault(); return; }
  if (e.code === 'Digit3') { setIntent('R'); e.preventDefault(); return; }
  const k = normalizeKey(e);
  if (k !== null) { keys.add(k); e.preventDefault(); updateKeyVis(); }
});
document.addEventListener('keyup', e => {
  const k = normalizeKey(e);
  if (k !== null) { keys.delete(k); updateKeyVis(); }
});
window.addEventListener('blur', () => { keys.clear(); updateKeyVis(); });

function clip(v, lim) { return Math.max(-lim, Math.min(lim, v)); }

let lastInferMs = 0;
let currentIntent = 'S';
let recording = false;
let recFrames = [0, 0];
async function pollStatus() {
  try {
    const r = await fetch('/status');
    const j = await r.json();
    lastInferMs = j.infer_ms;
    currentIntent = j.intent || 'S';
    recording = !!j.recording;
    recFrames = j.frames || [0, 0];
    const b = document.getElementById('recbtn');
    b.textContent = recording ? '■ Stop Record' : '● Start Record';
    b.classList.toggle('rec-on', recording);
    ['L','S','R'].forEach(it => {
      const el = document.getElementById('int-' + it);
      if (el) el.classList.toggle('active', it === currentIntent);
    });
  } catch (e) {}
}
setInterval(pollStatus, 500);

async function setIntent(it) {
  try {
    await fetch('/intent', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({intent: it}),
    });
    currentIntent = it;
  } catch (e) { console.error(e); }
}

// 5/17 시점 원본 패턴 — fire-and-forget keepalive.
// MJPEG 대역폭 줄였으므로 Wi-Fi 혼잡 환경에서도 큐 누적 없이 흐를 가능성.
setInterval(() => {
  if (keys.has(' ')) { steer = 0; speed = 0; }

  // Q/E 피벗 — speed=0 + 큰 steer 로 compute_LR 의 pivot 모드 진입.
  // 일반 누적 처리보다 우선. (W/S 와 동시 누름 시에도 피벗 우선)
  if (keys.has('q')) {
    steer = -PIVOT_STEER_MAG;   // CCW
    speed = 0;
  } else if (keys.has('e')) {
    steer = +PIVOT_STEER_MAG;   // CW
    speed = 0;
  } else {
    if (keys.has('w')) speed += STEP_SPEED;
    else if (keys.has('s')) speed -= STEP_SPEED;
    else speed *= SPEED_DECAY;
    if (keys.has('a')) steer -= STEP_STEER;
    else if (keys.has('d')) steer += STEP_STEER;
    else steer *= STEER_DECAY;

    // A/D 단독 누름 시 자동 전진 — 피벗 모드 회피, "전진하며 선회" 동작 보장
    if ((keys.has('a') || keys.has('d')) && !keys.has('w') && !keys.has('s')) {
      if (speed < TURN_MIN_SPEED) speed = TURN_MIN_SPEED;
    }
  }

  speed = clip(speed, MAX_SPEED);
  steer = clip(steer, MAX_STEER);

  fetch('/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({steer: steer, speed: speed}),
    keepalive: true
  }).catch(() => {});

  const recTxt = recording ? `🔴REC ${recFrames[0]}/${recFrames[1]}f  ` : '';
  document.getElementById('status').textContent =
    `${recTxt}intent=${currentIntent}  steer=${steer.toFixed(2)}  speed=${speed.toFixed(2)}  inf=${lastInferMs.toFixed(1)}ms  keys=[${[...keys].join(',')}]`;
}, 50);

async function toggleRecord() {
  const ep = recording ? '/stop_record' : '/start_record';
  try {
    const r = await fetch(ep, {method: 'POST'});
    const j = await r.json();
    recording = !!j.recording;
  } catch (e) { console.error(e); }
  const b = document.getElementById('recbtn');
  b.textContent = recording ? '■ Stop Record' : '● Start Record';
  b.classList.toggle('rec-on', recording);
}

async function emergencyStop() {
  keys.clear(); steer = 0; speed = 0; updateKeyVis();
  await fetch('/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({steer: 0, speed: 0})
  }).catch(() => {});
}
</script>
</body></html>
""".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(INDEX_HTML)))
            self.end_headers()
            self.wfile.write(INDEX_HTML)
            return
        for dev in (0, 1):
            if self.path == f"/stream{dev}":
                self._stream(dev)
                return
        if self.path == "/status":
            self._status()
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/control":
            self._control()
            return
        if self.path == "/start_record":
            path = state.start_recording()
            self._json({"recording": path is not None, "path": path})
            return
        if self.path == "/stop_record":
            res = state.stop_recording()
            if res is None:
                self._json({"recording": False})
            else:
                p, c = res
                self._json({"recording": False, "path": p, "frames": c})
            return
        if self.path == "/intent":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode())
                ok = state.set_intent(data.get("intent", "S"))
                self._json({"ok": ok, "intent": state.get_intent()})
            except Exception as e:
                self._json({"ok": False, "error": str(e)})
            return
        self.send_error(404)

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _control(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode())
            state.update_control(
                float(data.get("steer", 0.0)),
                float(data.get("speed", 0.0)),
            )
            self._json({"ok": True})
        except Exception as e:
            self._json({"ok": False, "error": str(e)})

    def _status(self):
        with state.lock:
            self._json({
                "infer_ms": round(state.infer_ms, 1),
                "intent": state.intent,
                "pred0": state.pred[0],
                "pred1": state.pred[1],
                "recording": state.recording,
                "frames": [state.frames_written[0], state.frames_written[1]],
            })

    def _stream(self, dev):
        boundary = "frame"
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header(
            "Content-Type",
            f"multipart/x-mixed-replace; boundary={boundary}",
        )
        self.end_headers()
        try:
            last_sent = None
            while True:
                jpeg = state.get_overlay_jpeg(dev)
                if jpeg is not None and jpeg is not last_sent:
                    self.wfile.write(
                        b"--" + boundary.encode() + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode()
                        + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
                    last_sent = jpeg
                else:
                    time.sleep(0.01)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    global rover
    print("== Drive + Road Following (dual, web) ==")
    print(f"모델: path-resnet18  | {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"[error] 모델 파일 없음: {MODEL_PATH}")
        return

    print("카메라 워커 시작 (cam0, cam1) ...")
    cam_workers = [CameraWorker(state, 0), CameraWorker(state, 1)]
    for w in cam_workers:
        w.start()

    for _ in range(80):
        ready = all(
            state.latest_bgr[w.device_id] is not None or w.dead
            for w in cam_workers
        )
        if ready:
            break
        time.sleep(0.1)

    if all(w.dead for w in cam_workers):
        print("양쪽 카메라 모두 사용 불가. 케이블/슬롯/nvargus-daemon 확인.")
        return
    if any(w.dead for w in cam_workers):
        print("[error] 듀얼 모델은 양쪽 카메라 필요 -> 종료")
        for w in cam_workers:
            w.stop()
        return

    print("rover serial 연결 시도 ...")
    rover = RoverSerial(ROVER_PORT, ROVER_BAUD)
    rover_worker = RoverWorker(state, rover)
    rover_worker.start()

    print("inference 워커 시작 ...")
    infer_worker = InferenceWorker(state)
    infer_worker.start()

    print()
    print(f"브라우저에서 접속:  http://192.168.0.42:{PORT}/")
    print("종료: Ctrl+C")
    print()

    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료 중...")
    finally:
        for w in cam_workers:
            w.stop()
        rover_worker.stop()
        infer_worker.stop()
        state.stop_recording()  # 녹화 중이었으면 파일 안전하게 닫기
        rover.close()
        server.server_close()


if __name__ == "__main__":
    main()
