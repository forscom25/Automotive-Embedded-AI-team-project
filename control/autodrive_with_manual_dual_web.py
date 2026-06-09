"""
자율 path-following + 수동 키보드 (drive_web 방식) 통합 + state machine + YOLO.

autodrive_road_following_dual_web.py 의 자율 주행 위에 drive_road_following_dual_web.py
의 WASD 키보드 수동 제어를 얹은 하이브리드 — 모드 토글로 전환:

  AUTO 모드     : path 모델 + state machine + YOLO 가 휠 명령 생성 (WASD 무시)
  MANUAL 모드   : 브라우저 WASD 키보드 입력으로 직접 조작 (auto 결과 무시)

전환:
  [START AUTO] / [STOP AUTO] 또는 'M' 키로 토글.
  AUTO 가 OFF 이면 자동으로 MANUAL 모드. (WASD 키 입력 처리)

키보드 (MANUAL 모드):
  W / S         전 / 후진 (속도 누적)
  A / D         전진하며 좌 / 우 선회 (단독 누름 시 자동 최소 전진 적용)
  Q / E         제자리 좌 / 우 피벗 (CCW / CW, speed=0 + 큰 steer)
  Space         E-STOP (모드 무관)
  M             AUTO ↔ MANUAL 토글
  1/2/3         intent = L / S / R

표시:
  - cam0 (right) / cam1 (left) 라이브 영상
  - 녹색 polyline = path 모델 예측
  - YOLO bbox    = cam0 에 검출 결과
  - 좌하단 텍스트 = [mode] intent inf yolo steer ...
  - 상단 steer 바

실행:
  $ python3 project/control/autodrive_with_manual_dual_web.py
"""

import collections
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import cv2
import numpy as np
import torch
from PIL import Image
import serial
from jetcam.csi_camera import CSICamera

from perception.drive_state_machine import (
    DriveState, DriveStateMachine,
    Perception, state_to_intent_speed,
)
from perception.sign_detector import Sign, SignDetector
from perception.voice_detector import VoiceDetector
from control.steer_math import (
    clip, compute_LR, predictions_to_steer, WheelConfig, SteerConfig,
)


# ==================== 설정 로드 ====================
# 튜닝 빈도 높은 파라미터는 control/configs/autodrive_with_manual.json 에서 로드.
# (UI / 캡처 / 시각화 / 디버그 상수는 코드 하단에 그대로 둠.)

CONFIG_PATH = os.path.join(SCRIPT_DIR, "configs", "autodrive_with_manual.json")

_DEFAULTS = {
    "model_path": "weights/rover_model_trained_0522_ver3.pth",
    "yolo_weights": "weights/best.engine",
    "kws_model_path": "weights/kws_legacy_cv_final.pth",
    "kws_model_type": "softmax",   # "softmax" (kws_model_cv/stage7) | "stream" (kws_stream)
    "lookahead_idx": 4,
    "default_intent": "S",
    "rover_port": "/dev/ttyUSB0",
    "rover_baud": 115200,
    "invert_controls": True,
    "cruise_speed": 0.20,
    "steer_kp": 1.5,
    "w_cam0": 1.0,
    "w_cam1": 0.0,
    "cam0_x_offset": 0.0,
    "cam1_x_offset": 0.0,
    "w_asymmetry": 0.0,
    "w_asymmetry_threshold": 0.3,
    "max_speed": 0.20,
    "max_steer": 1.0,
    "wheel_max": 0.35,
    "corner_gain": 1.0,
    "pivot_speed": 0.35,
    "pivot_deadzone": 0.02,
    "steer_trim": 0.0,
    "inference_fail_timeout_s": 0.5,
    "control_timeout_s": 0.5,
    "yolo_viz_cam1": True,
}


def _load_autodrive_config(path=CONFIG_PATH):
    cfg = dict(_DEFAULTS)
    if os.path.exists(path):
        with open(path) as f:
            user_cfg = json.load(f)
        for k, v in user_cfg.items():
            if k.startswith("_"):  # comment keys (_xxx_comment)
                continue
            cfg[k] = v
        print(f"[config] loaded: {path}")
    else:
        print(f"[config] not found, using defaults: {path}")
    return cfg


_CFG = _load_autodrive_config()

# ==================== 사용자 편집 영역 (config 로드) ====================

MODEL_PATH = os.path.join(PROJECT_DIR, _CFG["model_path"])
YOLO_WEIGHTS = os.path.join(PROJECT_DIR, _CFG["yolo_weights"])
KWS_MODEL_PATH = os.path.join(PROJECT_DIR, _CFG["kws_model_path"])
KWS_MODEL_TYPE = str(_CFG.get("kws_model_type", "softmax")).lower()

LOOKAHEAD_IDX = int(_CFG["lookahead_idx"])
DEFAULT_INTENT = str(_CFG["default_intent"])

ROVER_PORT = str(_CFG["rover_port"])
ROVER_BAUD = int(_CFG["rover_baud"])
INVERT_CONTROLS = bool(_CFG["invert_controls"])

CRUISE_SPEED = float(_CFG["cruise_speed"])
STEER_KP = float(_CFG["steer_kp"])
W_CAM0 = float(_CFG["w_cam0"])
W_CAM1 = float(_CFG["w_cam1"])
CAM0_X_OFFSET = float(_CFG["cam0_x_offset"])
CAM1_X_OFFSET = float(_CFG["cam1_x_offset"])
W_ASYMMETRY = float(_CFG["w_asymmetry"])
W_ASYMMETRY_THRESHOLD = float(_CFG["w_asymmetry_threshold"])
INFERENCE_FAIL_TIMEOUT_S = float(_CFG["inference_fail_timeout_s"])
CONTROL_TIMEOUT_S = float(_CFG["control_timeout_s"])

MAX_STEER = float(_CFG["max_steer"])
MAX_SPEED = float(_CFG["max_speed"])
WHEEL_MAX = float(_CFG["wheel_max"])
CORNER_GAIN = float(_CFG["corner_gain"])
PIVOT_SPEED = float(_CFG["pivot_speed"])
PIVOT_DEADZONE = float(_CFG["pivot_deadzone"])
STEER_TRIM = float(_CFG["steer_trim"])

YOLO_VIZ_CAM1 = bool(_CFG["yolo_viz_cam1"])

# ==================== 코드 상수 (config 미관리) ====================
# 캡처 / 스트리밍 / 시각화 / 디버그 — 거의 변경 없는 항목.

CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2
CAPTURE_FPS = 30
OUT_W = CAPTURE_WIDTH // DOWNSAMPLE   # 640
OUT_H = CAPTURE_HEIGHT // DOWNSAMPLE  # 360
JPEG_QUALITY = 70
PORT = 8080

SEND_PERIOD_S = 0.05         # 20Hz rover 송신
INFER_DEVICE = "cuda"        # "cuda" | "cpu"

# 시각화
TRAIL_LENGTH = 30            # 0 이면 trail 비활성
TRAIL_COLOR = (0, 200, 255)  # BGR (주황)

# 디버그
DEBUG_WHEELS = True          # 휠 명령 변화 시 콘솔에 L, R 출력

# ==========================================================


_WHEEL_CFG = WheelConfig(
    max_speed=MAX_SPEED, max_steer=MAX_STEER, wheel_max=WHEEL_MAX,
    pivot_speed=PIVOT_SPEED, pivot_deadzone=PIVOT_DEADZONE,
    steer_trim=STEER_TRIM, corner_gain=CORNER_GAIN,
)
_STEER_CFG = SteerConfig(
    lookahead_idx=LOOKAHEAD_IDX,
    cam0_x_offset=CAM0_X_OFFSET, cam1_x_offset=CAM1_X_OFFSET,
    w_cam0=W_CAM0, w_cam1=W_CAM1,
    w_asymmetry=W_ASYMMETRY, w_asymmetry_threshold=W_ASYMMETRY_THRESHOLD,
    steer_kp=STEER_KP, max_steer=MAX_STEER,
)


class RoverSerial:
    def __init__(self, port, baud):
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}  -- DRY-RUN (모터 명령 무시)")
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
    def __init__(self):
        self.lock = threading.Lock()
        # 카메라 raw + seq
        self.latest_bgr = {0: None, 1: None}
        self.bgr_seq = {0: 0, 1: 0}
        # 추론 결과
        self.pred = {0: None, 1: None}
        self.trail = {
            0: collections.deque(maxlen=max(TRAIL_LENGTH, 1)),
            1: collections.deque(maxlen=max(TRAIL_LENGTH, 1)),
        }
        self.infer_ms = 0.0
        self.last_infer_time = 0.0
        # 자율 steer (시각 frame, INVERT 미적용)
        self.auto_steer = 0.0
        self.auto_err = 0.0
        # 5점 path 예측 (cam 별 픽셀 x 5개)
        self.pts_pred = {0: None, 1: None}
        # 오버레이 JPEG
        self.latest_overlay_jpeg = {0: None, 1: None}
        # 모드
        self.autodrive_on = False
        self.estop = False
        # MANUAL 모드 키보드 입력 (drive_web 방식, INVERT 미적용)
        self.manual_steer = 0.0
        self.manual_speed = 0.0
        self.last_manual_time = 0.0
        # 수동 intent (FSM 이 LANE_FOLLOWING 일 때만 사용)
        self.auto_intent = DEFAULT_INTENT
        # FSM 결과 (InferenceWorker 가 매 tick 업데이트)
        self.fsm_state_name = "LANE_FOLLOWING"
        self.fsm_intent = DEFAULT_INTENT
        self.fsm_speed_factor = 1.0
        # 다음 FSM tick 에 주입할 Sign (브라우저 sign injection / 추후 YOLO)
        self.pending_sign = Sign.NONE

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

    def set_inference(self, pts0, pts1, lookahead0, lookahead1, steer, err, infer_ms):
        """pts0, pts1: [(x, y)]*5 픽셀.  lookahead*: 단일 (x, y) for trail."""
        with self.lock:
            self.pts_pred[0] = pts0
            self.pts_pred[1] = pts1
            self.pred[0] = lookahead0
            self.pred[1] = lookahead1
            if lookahead0 is not None:
                self.trail[0].append(lookahead0)
            if lookahead1 is not None:
                self.trail[1].append(lookahead1)
            self.auto_steer = steer
            self.auto_err = err
            self.infer_ms = infer_ms
            self.last_infer_time = time.time()

    def pts_snapshot(self, dev):
        with self.lock:
            return self.pts_pred[dev]

    def set_intent(self, intent):
        if intent not in ("L", "S", "R"):
            return False
        with self.lock:
            self.auto_intent = intent
            return True

    def get_intent(self):
        with self.lock:
            return self.auto_intent

    def inject_sign(self, sign_name):
        """브라우저 sign 버튼 → 다음 FSM tick 이 한 번 소비.
        sign_name: 'STOP', 'TURN_LEFT', 'TURN_RIGHT', 'PEDESTRIAN',
                   'TRAFFIC_RED', 'TRAFFIC_GREEN'
        (NPC 는 인지 채널 전용. 인젝션 불가)"""
        try:
            s = Sign[sign_name]
        except KeyError:
            return False
        with self.lock:
            self.pending_sign = s
        return True

    def consume_pending_sign(self):
        with self.lock:
            s = self.pending_sign
            self.pending_sign = Sign.NONE
            return s

    def set_fsm_result(self, state_name, intent, speed_factor):
        with self.lock:
            self.fsm_state_name = state_name
            self.fsm_intent = intent
            self.fsm_speed_factor = speed_factor

    def get_effective_intent(self):
        """FSM 이 LANE_FOLLOWING 이면 수동 intent, 아니면 FSM intent."""
        with self.lock:
            if self.fsm_state_name == "LANE_FOLLOWING":
                return self.auto_intent
            return self.fsm_intent

    def get_fsm_speed_factor(self):
        with self.lock:
            return self.fsm_speed_factor

    def trail_snapshot(self, dev):
        with self.lock:
            return list(self.trail[dev])

    def set_overlay_jpeg(self, dev, b):
        with self.lock:
            self.latest_overlay_jpeg[dev] = b

    def get_overlay_jpeg(self, dev):
        with self.lock:
            return self.latest_overlay_jpeg[dev]

    def set_autodrive(self, on):
        with self.lock:
            self.autodrive_on = bool(on)
            self.estop = False  # 새로 시작 시 estop 해제
            # AUTO 진입 시 manual 입력 즉시 초기화 (잔여 조작 무시)
            if self.autodrive_on:
                self.manual_steer = 0.0
                self.manual_speed = 0.0
            return self.autodrive_on

    def trigger_estop(self):
        with self.lock:
            self.estop = True
            self.autodrive_on = False
            self.manual_steer = 0.0
            self.manual_speed = 0.0

    def update_manual(self, steer, speed):
        """브라우저에서 50ms 마다 호출. drive_web 과 동일하게 INVERT 미적용 frame."""
        with self.lock:
            self.manual_steer = clip(steer, MAX_STEER)
            self.manual_speed = clip(speed, MAX_SPEED)
            self.last_manual_time = time.time()

    def manual_snapshot(self):
        with self.lock:
            return self.manual_steer, self.manual_speed, self.last_manual_time

    def control_snapshot(self):
        with self.lock:
            return (
                self.autodrive_on, self.estop,
                self.auto_steer, self.auto_err,
                self.last_infer_time, self.infer_ms,
            )


state = State()
rover = None


class CameraWorker(threading.Thread):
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
                fails = 0
            except Exception as e:
                fails += 1
                if fails == 1 or fails % 30 == 0:
                    print(f"[cam{dev}] read 실패 #{fails}: {e}")
                time.sleep(0.01)

    def stop(self):
        self._stop = True


def load_model(device):
    """MODEL_PATH 가 .pth 인 경우 같은 이름의 .engine 이 있으면 TRT 우선 사용."""
    from models.dual_road_path_model import (
        DualResNet18PathRegressor, TEST_TRANSFORMS, GUIDE_YS, ORIG_W,
    )
    engine_path = os.path.splitext(MODEL_PATH)[0] + ".engine"
    if os.path.exists(engine_path):
        try:
            from models.path_trt_inference import PathTrtModel
            model = PathTrtModel(engine_path, device=str(device))
            print(f"[path-model] TensorRT engine 사용: {engine_path}")
            return model, TEST_TRANSFORMS, GUIDE_YS, ORIG_W
        except Exception as e:
            print(f"[path-model] TRT 로드 실패 ({e}) → PyTorch fallback")
    model = DualResNet18PathRegressor(pretrained=False, freeze_backbone=False)
    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval().to(device)
    print(f"[path-model] PyTorch .pth 사용: {MODEL_PATH}")
    return model, TEST_TRANSFORMS, GUIDE_YS, ORIG_W


def preprocess(bgr, transform, device):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return transform(pil).unsqueeze(0).to(device)


def draw_path(frame, pts, color=(0, 255, 0)):
    """5점 polyline 그리기. pts: [(x, y)]*5."""
    if not pts: return
    np_pts = np.array([(int(x), int(y)) for x, y in pts], dtype=np.int32)
    cv2.polylines(frame, [np_pts], isClosed=False,
                  color=color, thickness=2, lineType=cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 4, color, -1)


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


def draw_steer_bar(frame, steer, w, h):
    """상단에 steer 바 그리기. 화면 중앙 기준 ±MAX_STEER 풀스케일."""
    cx = w // 2
    bar_w = w // 3
    y = 10
    cv2.rectangle(frame, (cx - bar_w // 2, y), (cx + bar_w // 2, y + 6),
                  (60, 60, 60), -1)
    cv2.line(frame, (cx, y - 2), (cx, y + 8), (200, 200, 200), 1)
    s_norm = clip(steer / MAX_STEER, 1.0)
    end_x = int(cx + s_norm * bar_w / 2)
    cv2.rectangle(frame, (cx, y), (end_x, y + 6), (0, 200, 255), -1)


# YOLO 클래스별 박스 색상 (BGR). traffic 은 HSV 결과에 따라 동적 처리.
_YOLO_COLOR = {
    "car":         (255, 128,   0),   # 진한 파랑
    "pedestrian":  (  0, 255, 255),   # 노랑
    "stop":        (  0,   0, 255),   # 빨강
    "traffic":     (200, 200, 200),   # 회색 (color unknown 기본)
    "turn_left":   (255, 200,   0),   # 청록
    "turn_right":  (255,   0, 255),   # 자홍
}


def draw_detections(frame, detections):
    """YOLO 검출 결과 시각화. detections: List[Detection]."""
    if not detections:
        return
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        cls = d.raw_class
        color = _YOLO_COLOR.get(cls, (180, 180, 180))
        # 신호등은 HSV 분류 결과로 색상 override
        if cls == "traffic" and d.traffic_color:
            if d.traffic_color == "red":
                color = (0, 0, 255)
            elif d.traffic_color == "green":
                color = (0, 220, 0)
        thickness = 3 if getattr(d, "passed_size_gate", True) else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        # 라벨 — 클래스 / conf / area_ratio (% 단위) / traffic 색상
        area_pct = getattr(d, "area_ratio", 0.0) * 100.0
        label = f"{cls} {d.conf:.2f} a={area_pct:.2f}%"
        if cls == "traffic" and d.traffic_color and d.traffic_color != "unknown":
            label += f" ({d.traffic_color})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 3), color, -1)
        cv2.putText(frame, label, (x1 + 3, ty - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


class InferenceWorker(threading.Thread):
    """카메라 raw → FSM tick → 모델 forward → pred / steer / overlay JPEG 갱신."""

    def __init__(self, state, fsm, sign_detector):
        super().__init__(daemon=True)
        self.state = state
        self.fsm = fsm
        self.sign_detector = sign_detector
        self._stop = False
        self.dead = False
        # 직전 frame 의 raw steer — FSM yaw 보정용. baseline 차감 없이 원본 값.
        # mount offset / 작은 정적 bias 는 FSM 의 YAW_STEER_THRESHOLD (≥ 0.20) 로 흡수.
        # sustained yaw (지속 선회) 도 raw 값이라 detect 됨.
        self._last_steer = 0.0

    def run(self):
        want_cuda = (INFER_DEVICE == "cuda") and torch.cuda.is_available()
        device = torch.device("cuda" if want_cuda else "cpu")
        print(f"[infer] device: {device}")
        try:
            model, transform, guide_ys, orig_w = load_model(device)
            print(f"[infer] 모델 로드 완료: path-resnet18")
        except Exception as e:
            print(f"[infer] 모델 로드 실패: {e}")
            self.dead = True
            return

        intent_map = {"L": 0, "S": 1, "R": 2}

        # warm-up
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            dummy_intent = torch.zeros(1, dtype=torch.long, device=device)
            for _ in range(3):
                _ = model(dummy, dummy, dummy_intent)
            if device.type == "cuda":
                torch.cuda.synchronize()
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
                # ---- FSM tick (sign detection + 상태 전이) ----
                pending = self.state.consume_pending_sign()
                if pending != Sign.NONE:
                    # 브라우저 수동 주입 시엔 NPC / sign_bbox 채널 비움
                    sign = pending
                    sign_area = 0.0
                    sign_bbox = None
                    npc_area = 0.0
                    npc_bbox = None
                else:
                    sign, _ = self.sign_detector.detect(f0, f1)
                    sign_area = self.sign_detector.last_sign_area_ratio
                    sign_bbox = self.sign_detector.last_sign_bbox
                    npc_area = self.sign_detector.last_npc_area_ratio
                    npc_bbox = self.sign_detector.last_npc_bbox
                self.fsm.tick(Perception(
                    detected_sign=sign,
                    sign_area_ratio=sign_area,
                    sign_bbox=sign_bbox,
                    npc_area_ratio=npc_area,
                    npc_bbox=npc_bbox,
                    image_width=OUT_W, image_height=OUT_H,
                    rover_steer_cmd=self._last_steer,
                ))
                fsm_state = self.fsm.state
                fsm_intent, speed_factor = state_to_intent_speed(fsm_state)
                self.state.set_fsm_result(fsm_state.name, fsm_intent, speed_factor)

                # FSM 우선, LANE_FOLLOWING 이면 수동 intent
                intent_str = self.state.get_effective_intent()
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

                # 픽셀 좌표 + 5점 리스트
                px0_arr = [int(max(0, min(OUT_W - 1, (nx + 1.0) * 0.5 * OUT_W)))
                           for nx in nx0_arr]
                px1_arr = [int(max(0, min(OUT_W - 1, (nx + 1.0) * 0.5 * OUT_W)))
                           for nx in nx1_arr]
                pts0 = list(zip(px0_arr, guide_ys))
                pts1 = list(zip(px1_arr, guide_ys))
                lookahead0 = pts0[LOOKAHEAD_IDX]
                lookahead1 = pts1[LOOKAHEAD_IDX]

                steer, err = predictions_to_steer(nx0_arr, nx1_arr, _STEER_CFG)
                # 다음 frame 의 FSM yaw 보정용 — raw steer 그대로 (baseline 차감 X).
                # sustained yaw 도 detect 가능. mount offset 은 FSM 임계로 흡수.
                self._last_steer = steer
                self.state.set_inference(
                    pts0, pts1, lookahead0, lookahead1, steer, err, infer_ms,
                )

                # overlay JPEG 인코딩
                autodrive_on, estop, _, _, _, _ = self.state.control_snapshot()
                # 오버레이 mode 표시 — AUTO / MANUAL / E-STOP
                if estop:
                    tag = "E-STOP"
                elif autodrive_on:
                    tag = "AUTO"
                else:
                    tag = "MANUAL"
                # E-STOP: 빨강, AUTO: 초록, MANUAL: 노랑
                tag_color = ((0, 0, 255) if estop else
                             (0, 255, 0) if autodrive_on else (0, 200, 255))
                # cam0 검출은 state machine 결정에 이미 사용된 결과 재사용
                yolo_dets_by_cam = {0: list(self.sign_detector.last_detections), 1: []}
                # cam1 은 시각화 전용 추가 추론
                if YOLO_VIZ_CAM1:
                    try:
                        yolo_dets_by_cam[1] = self.sign_detector._raw_detect(f1)
                    except Exception as e:
                        print(f"[yolo cam1] 실패: {e}")
                        yolo_dets_by_cam[1] = []
                for dev, frame, pts in (
                    (0, f0, pts0),
                    (1, f1, pts1),
                ):
                    f = frame.copy()
                    if TRAIL_LENGTH > 0:
                        draw_trail(f, self.state.trail_snapshot(dev))
                    draw_detections(f, yolo_dets_by_cam[dev])
                    draw_path(f, pts, color=(0, 255, 0))
                    # LOOKAHEAD 점 강조
                    la = pts[LOOKAHEAD_IDX]
                    cv2.circle(f, la, 8, (0, 255, 255), 2)
                    cv2.line(f, (OUT_W // 2, OUT_H - 1), la, (0, 255, 0), 1, cv2.LINE_AA)
                    draw_steer_bar(f, steer, OUT_W, OUT_H)
                    label = "cam0 (right)" if dev == 0 else "cam1 (left)"
                    cv2.putText(f, label, (10, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    n_det = len(yolo_dets_by_cam[dev])
                    cv2.putText(
                        f, f"[path] intent={intent_str} inf={infer_ms:5.1f}ms"
                        f" yolo={n_det} steer={steer:+.2f}  {tag}",
                        (10, OUT_H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, tag_color, 1,
                    )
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


class ControlWorker(threading.Thread):
    """모드 별 휠 명령 송신.

    AUTO:   추론 fresh 면 auto_steer + CRUISE_SPEED × FSM speed_factor
    MANUAL: 브라우저 manual_steer / manual_speed (50ms keepalive). 입력 stale 면 0.
    ESTOP:  무조건 0.
    """

    def __init__(self, state, rover):
        super().__init__(daemon=True)
        self.state = state
        self.rover = rover
        self._stop = False

    def run(self):
        last_LR = None
        while not self._stop:
            (autodrive_on, estop, auto_steer, auto_err,
             last_infer_time, _) = self.state.control_snapshot()

            infer_stale = (time.time() - last_infer_time) > INFERENCE_FAIL_TIMEOUT_S \
                          if last_infer_time > 0 else True

            mode = "ESTOP"
            if estop:
                L, R = 0.0, 0.0
            elif autodrive_on:
                # AUTO 모드
                if infer_stale:
                    mode = "STALE"
                    L, R = 0.0, 0.0
                else:
                    mode = "AUTO"
                    steer = auto_steer
                    speed_factor = self.state.get_fsm_speed_factor()
                    speed = CRUISE_SPEED * speed_factor
                    if speed_factor == 0.0:
                        # 정지 state (STOP_WAIT/RED_WAIT/ROUNDABOUT_ENTRY/NPC_YIELD):
                        # compute_LR 의 pivot 모드 (steer != 0 → 제자리 회전) 우회.
                        L, R = 0.0, 0.0
                    else:
                        if INVERT_CONTROLS:
                            steer = -steer
                            speed = -speed
                        steer += STEER_TRIM
                        L, R = compute_LR(steer, speed, _WHEEL_CFG)
            else:
                # MANUAL 모드 — 브라우저 WASD 입력
                m_steer, m_speed, last_m_time = self.state.manual_snapshot()
                manual_stale = (last_m_time == 0.0) or \
                               (time.time() - last_m_time > CONTROL_TIMEOUT_S)
                if manual_stale:
                    mode = "IDLE"
                    L, R = 0.0, 0.0
                else:
                    mode = "MANUAL"
                    steer = m_steer
                    speed = m_speed
                    if INVERT_CONTROLS:
                        steer = -steer
                        speed = -speed
                    L, R = compute_LR(steer, speed, _WHEEL_CFG)

            self.rover.set_wheels(L, R)
            if DEBUG_WHEELS:
                cur = (round(L, 3), round(R, 3))
                if last_LR is None or cur != last_LR:
                    print(f"[wheels:{mode}] L={L:+.3f} R={R:+.3f}")
                    last_LR = cur
            time.sleep(SEND_PERIOD_S)

    def stop(self):
        self._stop = True


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Autodrive Road Following</title>
<style>
  body { background:#0f0f0f; color:#eee; font-family: monospace; margin:0; padding:8px; }
  h2 { margin: 4px 0 8px 0; font-weight: normal; }
  .cams { display: flex; gap: 8px; max-width: 1280px; }
  .camcol { flex: 1; min-width: 0; }
  .camlabel { font-size: 12px; color: #888; margin-bottom: 4px; }
  .cam { width: 100%; border: 1px solid #333; display:block; }
  #status { padding: 8px 10px; background: #1a1a1a; margin-top: 8px; font-size: 14px;
            line-height: 1.6em; }
  button { padding: 12px 24px; font-size: 15px; margin: 4px 4px 4px 0;
           background: #1f6feb; color: white; border: none; border-radius: 6px;
           cursor: pointer; font-family: monospace; font-weight: bold; }
  button.auto-on { background: #2ea043; }
  button.estop  { background: #c33; }
  button.intent { background:#444; min-width:60px; }
  button.intent.active { background:#1f6feb; box-shadow: 0 0 0 2px #fff inset; }
  .legend { font-size: 12px; color: #aaa; margin-top: 8px; line-height: 1.6em; }
  .swatch { display:inline-block; width: 12px; height: 12px; vertical-align: middle;
            margin-right: 4px; border-radius: 2px; }
  .help { font-size: 12px; color: #888; margin-top: 8px; line-height: 1.6em; }
</style></head>
<body>
<h2>Autodrive + Manual (Hybrid) <span style="color:#888;font-size:13px">(AUTO/MANUAL 모드 전환 가능)</span></h2>
<div class="cams">
  <div class="camcol"><div class="camlabel">cam1 (left)</div><img class="cam" src="/stream1" alt="cam1" /></div>
  <div class="camcol"><div class="camlabel">cam0 (right)</div><img class="cam" src="/stream0" alt="cam0" /></div>
</div>
<div id="status">connecting...</div>
<div>
  <button id="autobtn" onclick="toggleAuto()">▶ START AUTO</button>
  <button class="estop" onclick="emergencyStop()">■ EMERGENCY STOP</button>
</div>
<div style="margin-top:6px;">
  Intent (수동):
  <button class="intent" id="int-L" onclick="setIntent('L')">[1] ← L</button>
  <button class="intent" id="int-S" onclick="setIntent('S')">[2] ↑ S</button>
  <button class="intent" id="int-R" onclick="setIntent('R')">[3] → R</button>
  <span style="color:#888;font-size:12px">  FSM 이 LANE_FOLLOWING 일 때만 유효</span>
</div>
<div style="margin-top:6px;">
  Sign inject (FSM 테스트):
  <button class="intent" onclick="injectSign('TURN_LEFT')">↺ TURN_LEFT</button>
  <button class="intent" onclick="injectSign('TURN_RIGHT')">↻ TURN_RIGHT</button>
  <button class="intent" onclick="injectSign('STOP')">■ STOP</button>
  <button class="intent" onclick="injectSign('PEDESTRIAN')">🚶 PED</button>
  <button class="intent" onclick="injectSign('TRAFFIC_RED')">🔴 RED</button>
  <button class="intent" onclick="injectSign('TRAFFIC_GREEN')">🟢 GREEN</button>
</div>
<div class="legend">
  <span class="swatch" style="background:#00ff00"></span>예측 중앙선
  &nbsp;&nbsp;<span class="swatch" style="background:#ffc800"></span>과거 trail
  &nbsp;&nbsp;<span class="swatch" style="background:#ffc800;width:24px;height:6px;border-radius:0"></span>steer bar (상단)
</div>
<p class="help">
  <b>AUTO 모드</b>: START AUTO (또는 <b>M</b> 키) — path 모델 + state machine + YOLO 가 휠 명령 생성.<br>
  <b>MANUAL 모드</b>: AUTO OFF 상태에서 <b>W/S/A/D</b> 키로 직접 조작 (drive_web 동일 방식).<br>
  <b>Space</b>: 즉시 정지 (모드 무관). <b>1/2/3</b>: intent L/S/R. 추론 stale (>0.5s) 시 자동 0.<br>
  AUTO 진입 시 manual 입력 누적값이 초기화돼 잔여 조작이 사라짐. 안전을 위해 브라우저 창이 포커스 잃으면 키 입력 무효.
</p>

<script>
let autoOn = false;

async function pollStatus() {
  try {
    const r = await fetch('/status');
    const j = await r.json();
    autoOn = j.autodrive_on;
    const b = document.getElementById('autobtn');
    b.textContent = autoOn ? '■ STOP AUTO' : '▶ START AUTO';
    b.classList.toggle('auto-on', autoOn);
    const stale = (j.pred_age_ms < 0) || (j.pred_age_ms > 500);
    const modeTxt = j.estop ? 'E-STOP' : (autoOn ? (stale ? 'AUTO (STALE!)' : 'AUTO') : 'IDLE');
    document.getElementById('status').innerHTML =
      `mode: <b>${modeTxt}</b>   intent: <b style="color:#ffc800">${j.intent}</b>` +
      `   FSM: <b style="color:#7cf">${j.fsm_state}</b>   speed_factor: ${j.fsm_speed_factor}` +
      `<br>auto_steer = ${j.auto_steer.toFixed(2)}   err = ${j.auto_err.toFixed(2)}` +
      `<br>infer = ${j.infer_ms.toFixed(1)} ms   pred_age = ${j.pred_age_ms < 0 ? 'n/a' : j.pred_age_ms.toFixed(0)+' ms'}`;
    // intent 버튼 active 표시
    ['L','S','R'].forEach(it => {
      const el = document.getElementById('int-' + it);
      if (el) el.classList.toggle('active', it === j.intent);
    });
  } catch (e) {
    document.getElementById('status').textContent = 'disconnected';
  }
}

async function setIntent(it) {
  try {
    await fetch('/intent', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({intent: it}),
    });
  } catch (e) { console.error(e); }
}

async function injectSign(name) {
  try {
    await fetch('/sign', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sign: name}),
    });
  } catch (e) { console.error(e); }
}

// ---- MANUAL 모드 키보드 (drive_web 동일 패턴) ----
const KEY_STEP_STEER = 0.10;
const KEY_STEP_SPEED = 0.02;
const STEER_DECAY = 0.5;
const SPEED_DECAY = 0.85;
const KEY_MAX_STEER = 1.0;
const KEY_MAX_SPEED = 0.2;
// A/D 단독 누름 시 강제되는 최소 전진 속도 (PIVOT_DEADZONE 보다 커야 차동 모드 진입)
const TURN_MIN_SPEED = 0.10;
// Q/E 피벗 시 steer 강제값
const PIVOT_STEER_MAG = 1.0;
let manualSteer = 0.0;
let manualSpeed = 0.0;
const keys = new Set();

function normalizeKey(e) {
  switch (e.code) {
    case 'KeyW': return 'w';
    case 'KeyA': return 'a';
    case 'KeyS': return 's';
    case 'KeyD': return 'd';
    case 'KeyQ': return 'q';   // CCW 피벗
    case 'KeyE': return 'e';   // CW 피벗
  }
  return null;
}

document.addEventListener('keydown', e => {
  if (e.code === 'Digit1') { setIntent('L'); e.preventDefault(); return; }
  if (e.code === 'Digit2') { setIntent('S'); e.preventDefault(); return; }
  if (e.code === 'Digit3') { setIntent('R'); e.preventDefault(); return; }
  if (e.code === 'Space')  { e.preventDefault(); emergencyStop(); return; }
  if (e.code === 'KeyM')   { e.preventDefault(); toggleAuto(); return; }
  const k = normalizeKey(e);
  if (k !== null && !autoOn) { keys.add(k); e.preventDefault(); }
});
document.addEventListener('keyup', e => {
  const k = normalizeKey(e);
  if (k !== null) { keys.delete(k); }
});
window.addEventListener('blur', () => { keys.clear(); });

function clip(v, lim) { return Math.max(-lim, Math.min(lim, v)); }

// AUTO ↔ MANUAL 무관하게 50ms 마다 호출.
// AUTO 모드일 땐 서버가 manual 입력 무시 → 안전. 그래도 키 입력만은 처리 안 함 (위 keys.add 조건).
setInterval(() => {
  if (autoOn) {
    // AUTO 진입 시 manual 누적값 즉시 초기화
    manualSteer = 0; manualSpeed = 0;
  } else {
    // Q/E 피벗 — speed=0 + 큰 steer 로 compute_LR 의 pivot 모드 진입.
    if (keys.has('q')) {
      manualSteer = -PIVOT_STEER_MAG;   // CCW
      manualSpeed = 0;
    } else if (keys.has('e')) {
      manualSteer = +PIVOT_STEER_MAG;   // CW
      manualSpeed = 0;
    } else {
      if (keys.has('w')) manualSpeed += KEY_STEP_SPEED;
      else if (keys.has('s')) manualSpeed -= KEY_STEP_SPEED;
      else manualSpeed *= SPEED_DECAY;
      if (keys.has('a')) manualSteer -= KEY_STEP_STEER;
      else if (keys.has('d')) manualSteer += KEY_STEP_STEER;
      else manualSteer *= STEER_DECAY;

      // A/D 단독 누름 시 자동 전진 — 피벗 모드 회피
      if ((keys.has('a') || keys.has('d')) && !keys.has('w') && !keys.has('s')) {
        if (manualSpeed < TURN_MIN_SPEED) manualSpeed = TURN_MIN_SPEED;
      }
    }
    manualSteer = clip(manualSteer, KEY_MAX_STEER);
    manualSpeed = clip(manualSpeed, KEY_MAX_SPEED);
  }
  fetch('/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({steer: manualSteer, speed: manualSpeed}),
    keepalive: true
  }).catch(() => {});
}, 50);

setInterval(pollStatus, 250);

async function toggleAuto() {
  try {
    const r = await fetch('/auto', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({on: !autoOn})
    });
    const j = await r.json();
    autoOn = j.autodrive_on;
    if (autoOn) { keys.clear(); manualSteer = 0; manualSpeed = 0; }
  } catch (e) { console.error(e); }
}

async function emergencyStop() {
  keys.clear(); manualSteer = 0; manualSpeed = 0;
  try {
    await fetch('/estop', {method: 'POST'});
  } catch (e) { console.error(e); }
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
        if self.path == "/auto":
            self._auto()
            return
        if self.path == "/estop":
            state.trigger_estop()
            self._json({"ok": True, "estop": True})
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
        if self.path == "/sign":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode())
                ok = state.inject_sign(data.get("sign", "NONE"))
                self._json({"ok": ok})
            except Exception as e:
                self._json({"ok": False, "error": str(e)})
            return
        if self.path == "/control":
            # MANUAL 모드 키보드 keepalive (drive_web 동일 패턴)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode())
                state.update_manual(
                    float(data.get("steer", 0.0)),
                    float(data.get("speed", 0.0)),
                )
                self._json({"ok": True})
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

    def _auto(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode())
            on = bool(data.get("on", False))
            new_state = state.set_autodrive(on)
            self._json({"ok": True, "autodrive_on": new_state})
        except Exception as e:
            self._json({"ok": False, "error": str(e)})

    def _status(self):
        with state.lock:
            now = time.time()
            age_ms = (now - state.last_infer_time) * 1000 \
                     if state.last_infer_time > 0 else -1
            # 사용자가 보는 effective intent (FSM 우선)
            effective_intent = (state.auto_intent
                                if state.fsm_state_name == "LANE_FOLLOWING"
                                else state.fsm_intent)
            self._json({
                "autodrive_on": state.autodrive_on,
                "estop": state.estop,
                "auto_steer": round(state.auto_steer, 3),
                "auto_err":  round(state.auto_err, 3),
                "infer_ms":  round(state.infer_ms, 1),
                "pred_age_ms": round(age_ms, 1),
                "intent": effective_intent,
                "manual_intent": state.auto_intent,
                "fsm_state": state.fsm_state_name,
                "fsm_intent": state.fsm_intent,
                "fsm_speed_factor": round(state.fsm_speed_factor, 2),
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
    print("== Autodrive Road Following (dual, web) ==")
    print(f"모델: path-resnet18  | {MODEL_PATH}")
    # .pth (PyTorch) 또는 .engine (TRT) 둘 중 하나라도 있으면 OK.
    engine_path = os.path.splitext(MODEL_PATH)[0] + ".engine"
    if not os.path.exists(MODEL_PATH) and not os.path.exists(engine_path):
        print(f"[error] 모델 파일 없음: {MODEL_PATH} (.pth / .engine 둘 다 없음)")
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
    if any(w.dead for w in cam_workers):
        print("[error] 듀얼 모델은 양쪽 카메라 필요 -> 종료")
        for w in cam_workers:
            w.stop()
        return

    print("rover serial 연결 시도 ...")
    rover = RoverSerial(ROVER_PORT, ROVER_BAUD)

    print(f"FSM + VoiceDetector 초기화 (KWS model: {os.path.basename(KWS_MODEL_PATH)}, "
          f"type={KWS_MODEL_TYPE}) ...")
    fsm = DriveStateMachine(log=True)
    # sign_detector = SignDetector(weights=YOLO_WEIGHTS)
    if KWS_MODEL_TYPE == "stream":
        from perception.voice_detector_stream import VoiceDetectorStream
        sign_detector = VoiceDetectorStream(KWS_MODEL_PATH, mic_device=0)
    else:
        sign_detector = VoiceDetector(KWS_MODEL_PATH, mic_device=0)

    print("inference 워커 시작 ...")
    infer_worker = InferenceWorker(state, fsm, sign_detector)
    infer_worker.start()

    print("control 워커 시작 (AUTO 는 STOPPED 상태로 대기) ...")
    ctrl_worker = ControlWorker(state, rover)
    ctrl_worker.start()

    print()
    print(f"브라우저에서 접속:  http://172.16.226.255:{PORT}/")
    print("브라우저에서 START AUTO 누르면 자율 주행 시작.")
    print("종료: Ctrl+C")
    print()

    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료 중...")
    finally:
        state.trigger_estop()
        time.sleep(0.1)
        for w in cam_workers:
            w.stop()
        infer_worker.stop()
        ctrl_worker.stop()
        rover.close()
        server.server_close()


if __name__ == "__main__":
    main()
