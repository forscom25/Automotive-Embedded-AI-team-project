"""
Dual-input road following 실시간 주행 (SKELETON)

CSI 카메라 두 대(cam0, cam1)를 30Hz 로 캡처하고, 학습된 dual 모델로
도로 중심 좌표 (x0, y0, x1, y1) 을 예측 → 단순 P 컨트롤러로 변환해
rover 휠 명령({"T":1,"L":..,"R":..}) 전송.

본 파일은 *뼈대* 만 작성. 실제 튜닝 포인트는 # TODO 로 표시.
모델 학습이 끝나면 MODEL_PATH 만 가리키면 바로 돌릴 수 있도록 함.

실행:
  $ python3 project/drive_road_following_dual.py
  종료: Ctrl+C  (자동으로 wheels=0 송신)
"""

import json
import os
import signal
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)  # jetcam 임포트용

import cv2
import numpy as np
import serial
import torch
from jetcam.csi_camera import CSICamera
from PIL import Image


# ==================== 사용자 편집 영역 ====================

# ---- 모델 ----
MODEL_KIND = "resnet18"   # "resnet18" | "alexnet"
MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "road_following_dual_resnet18_model.pth")
# TODO: TensorRT 엔진(.engine) 로딩으로 교체할 hook 자리. 현재는 PyTorch eager.

# ---- 카메라 ----
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2            # 출력 640x360 (학습 transform 이 224 로 다시 resize)
CAPTURE_FPS = 30

# ---- rover 시리얼 ----
ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200

# ---- 제어 매핑 ----
# 카메라가 후방에 설치돼 있어 시각상 "앞"이 rover 의 후진. drive_web.py 와 동일.
INVERT_CONTROLS = True

# 출력 한계 (휠 PWM 비율)
MAX_STEER = 1.0           # 1.0 = 안쪽 바퀴 정지(가장 tight). 초과 금지
MAX_SPEED = 0.7          # 저속 baseline. 안정화 후 점진 증가

# 베이스 전진 속도 (steer 와 무관하게 항상 이 속도로 전진 시도)
CRUISE_SPEED = 0.2      # TODO: curve 클 때 자동 감속(speed = CRUISE * (1 - k*|err|)) 검토

# 조향 P 게인. err_norm ∈ [-1, +1] (화면 중심 기준 정규화 x 오차) -> steer
STEER_KP = 1.5            # TODO: 트랙에서 보고 0.6 ~ 1.8 사이 튜닝

# 회전 공격성 (compute_LR 의 differential 배수).
#   1.0 = 기존 (s=1.0 에서 안쪽 바퀴 정지, 마찰로 stall 가능)
#   1.5 = s=1.0 에서 안쪽 -0.5*base (전진하면서 급커브)  ← 권장
#   2.0 = s=1.0 에서 안쪽 -base / 바깥 +base (제자리 회전 / tank turn)
# 차선 추종은 시각 입력 단절 피하려고 1.4~1.6 권장. 90도 커브 잘 안 돌면 1.7~1.8 까지.
PIVOT_K = 1.5

# 곡선 자동 감속:  speed = CRUISE_SPEED * max(MIN_SPEED_RATIO, 1 - SLOW_K * |err_norm|)
# err_norm ∈ [0, 1]. SLOW_K=0.6 이면 err=1.0 (saturation) 에서 속도 40% 까지 감소.
SLOW_K = 0.6
MIN_SPEED_RATIO = 0.35    # 너무 느려지면 모터 dead zone 에서 안 움직임. 최소 35% 유지.

# 좌/우 카메라 가중치 (둘 다 1.0 이면 평균). 한쪽 카메라가 더 신뢰가능하면 조정.
W_CAM0 = 0.5
W_CAM1 = 0.5

# ---- 안전 ----
INFERENCE_FAIL_TIMEOUT_S = 0.5   # 이 시간 동안 새 추론 못 받으면 정지
CONTROL_PERIOD_S = 0.05           # 20Hz rover 송신 주기 (추론은 별도 스레드)

# ---- 디버그/시각화 ----
SHOW_PREVIEW = False      # True 면 cv2 창에 cam1|cam0 hstack + 마커 표시
PRINT_HZ = 2.0            # 콘솔 status 출력 주기

# ==========================================================


# ---- 모델 로드 (infer_road_following_dual.py 와 동일 패턴) ----

def load_model(device):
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
        raise ValueError(f"알 수 없는 MODEL_KIND: {MODEL_KIND!r}")

    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, TEST_TRANSFORMS, denormalize_xy


def preprocess(frame_bgr, transform, device):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return transform(pil).unsqueeze(0).to(device)


# ---- rover ----

class RoverSerial:
    def __init__(self, port, baud):
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}  -- DRY-RUN 모드 (모터 명령 무시)")
            self.ser = None
            self.ok = False

    def set_wheels(self, L, R):
        if not self.ok:
            return
        try:
            self.ser.write((json.dumps({"T": 1, "L": L, "R": R}) + "\n").encode())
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


def clip(v, lim):
    return max(min(v, lim), -lim)


def compute_LR(steer, speed):
    """좌우 휠 분배 (PIVOT_K 로 회전 공격성 조절, 안쪽 바퀴 reverse 허용).
    drive_web.compute_LR 와 달리 max(0, ..) 으로 음수 clamp 안 함 — 안쪽 바퀴가
    음수가 되면 더 작은 회전반경을 그릴 수 있음 (마찰 stall 회피).
    PIVOT_K=1.0 이면 기존 동작과 동등.
    """
    s = clip(steer, MAX_STEER)
    base = abs(speed)
    L = clip(base * (1.0 - PIVOT_K * s), MAX_SPEED)   # 음수면 후진 → 더 tight 한 회전
    R = clip(base * (1.0 + PIVOT_K * s), MAX_SPEED)
    if speed < 0:
        L, R = -L, -R
    return -L, -R


# ---- 카메라 워커 (drive_web.CameraWorker 단순화) ----

class CameraWorker(threading.Thread):
    def __init__(self, device_id):
        super().__init__(daemon=True)
        self.device_id = device_id
        self._stop = False
        self.cam = None
        self.dead = False
        self._lock = threading.Lock()
        self._latest_bgr = None
        self._frame_ts = 0.0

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
            first = self.cam.read()
            if first is None:
                raise RuntimeError("첫 프레임 None")
            print(f"[cam{dev}] OK  shape={first.shape}")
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
                with self._lock:
                    self._latest_bgr = bgr
                    self._frame_ts = time.time()
                fails = 0
            except Exception as e:
                fails += 1
                if fails == 1 or fails % 30 == 0:
                    print(f"[cam{dev}] read 실패 #{fails}: {e}")
                time.sleep(0.01)

    def latest(self):
        with self._lock:
            return self._latest_bgr, self._frame_ts

    def stop(self):
        self._stop = True


# ---- 공유 추론 결과 ----

class InferenceState:
    """추론 스레드가 쓰고, 제어 스레드가 읽음."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pred_steer = 0.0           # 최종 적용할 steer (이미 매핑된 값)
        self.pred_speed_scale = 1.0     # CRUISE_SPEED 에 곱할 배수 (커브 감속)
        self.last_update = 0.0
        self.last_pred_px = None        # (px0, py0, px1, py1)  디버그용

    def update(self, steer, speed_scale, pred_px):
        with self.lock:
            self.pred_steer = steer
            self.pred_speed_scale = speed_scale
            self.last_pred_px = pred_px
            self.last_update = time.time()

    def get(self):
        with self.lock:
            return (self.pred_steer, self.pred_speed_scale,
                    self.last_update, self.last_pred_px)


# ---- 핵심: 예측 -> steer 매핑 ----

def predictions_to_steer(px0, py0, px1, py1, W, H):
    """예측된 도로 중심 픽셀 좌표 -> (steer, speed_scale).

    steer       ∈ [-MAX_STEER, +MAX_STEER]    (KP * err 클리핑)
    speed_scale ∈ [MIN_SPEED_RATIO, 1.0]      커브 자동 감속용 배수.

    TODO:
      - py(세로 좌표) 도 같이 써서 '얼마나 멀리 보이는 점인가' 가중
      - 좌/우 카메라 시차(parallax) 보정 (캘리브레이션 안 했다면 일단 무시)
      - PD / 저역통과 필터로 흔들림 감소
      - dead zone (작은 err 는 0 으로) 추가
    """
    err0 = (px0 - W / 2.0) / (W / 2.0)   # ∈ [-1, +1]
    err1 = (px1 - W / 2.0) / (W / 2.0)
    err = (W_CAM0 * err0 + W_CAM1 * err1) / max(1e-6, (W_CAM0 + W_CAM1))
    steer = clip(STEER_KP * err, MAX_STEER)
    speed_scale = max(MIN_SPEED_RATIO, 1.0 - SLOW_K * abs(err))
    return steer, speed_scale


# ---- 추론 스레드 ----

class InferenceWorker(threading.Thread):
    def __init__(self, cam0, cam1, model, transform, denormalize_xy, device, state):
        super().__init__(daemon=True)
        self.cam0 = cam0
        self.cam1 = cam1
        self.model = model
        self.transform = transform
        self.denormalize_xy = denormalize_xy
        self.device = device
        self.state = state
        self._stop = False
        self.infer_ms = []   # 최근 추론 latency (debug)

    def run(self):
        with torch.no_grad():
            while not self._stop:
                f0, ts0 = self.cam0.latest()
                f1, ts1 = self.cam1.latest()
                if f0 is None or f1 is None:
                    time.sleep(0.01)
                    continue

                t0 = time.perf_counter()
                x0 = preprocess(f0, self.transform, self.device)
                x1 = preprocess(f1, self.transform, self.device)
                pred = self.model(x0, x1)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                self.infer_ms.append((time.perf_counter() - t0) * 1000)
                if len(self.infer_ms) > 60:
                    self.infer_ms = self.infer_ms[-60:]

                nx0, ny0, nx1, ny1 = pred.cpu().numpy()[0].tolist()
                H, W = f0.shape[:2]
                px0, py0 = self.denormalize_xy(nx0, ny0, W, H)
                px1, py1 = self.denormalize_xy(nx1, ny1, W, H)

                steer, speed_scale = predictions_to_steer(px0, py0, px1, py1, W, H)
                self.state.update(steer, speed_scale, (px0, py0, px1, py1))

    def stop(self):
        self._stop = True


# ---- 제어 스레드 ----

class ControlWorker(threading.Thread):
    def __init__(self, rover, state):
        super().__init__(daemon=True)
        self.rover = rover
        self.state = state
        self._stop = False

    def run(self):
        while not self._stop:
            steer, speed_scale, ts, _ = self.state.get()
            stale = (time.time() - ts) > INFERENCE_FAIL_TIMEOUT_S if ts > 0 else True

            if stale:
                # 추론이 멈춤 -> 즉시 정지 (안전)
                L, R = 0.0, 0.0
            else:
                speed = CRUISE_SPEED * speed_scale     # 커브 자동 감속
                if INVERT_CONTROLS:
                    steer = -steer
                    speed = -speed
                L, R = compute_LR(steer, speed)

            self.rover.set_wheels(L, R)
            time.sleep(CONTROL_PERIOD_S)

    def stop(self):
        self._stop = True


# ---- 프리뷰 (옵션) ----

def draw_overlay(f0, f1, pred_px, steer):
    if pred_px is None:
        return np.hstack([f1, f0])
    px0, py0, px1, py1 = pred_px
    H, W = f0.shape[:2]
    for frame, x, y in ((f0, px0, py0), (f1, px1, py1)):
        cv2.circle(frame, (x, y), 12, (0, 255, 0), 2)
        cv2.line(frame, (W // 2, H - 1), (x, y), (0, 255, 0), 1, cv2.LINE_AA)
    combined = np.hstack([f1, f0])
    cv2.putText(combined, f"steer={steer:+.2f}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return combined


# ---- main ----

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"모델: {MODEL_KIND}  | {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"[error] 모델 파일 없음: {MODEL_PATH}")
        return

    model, transform, denormalize_xy = load_model(device)
    print("모델 로드 완료")

    # Warm-up: 첫 추론은 CUDA kernel lazy compile/autotune 으로 1~2초 걸림.
    # 워커 시작 후 그 시간 동안 stale timeout 걸려서 정지 명령 나가는 걸 방지.
    print("모델 warm-up 중...")
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        for _ in range(3):
            _ = model(dummy, dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
    print("warm-up 완료")

    cam0 = CameraWorker(0)
    cam1 = CameraWorker(1)
    cam0.start()
    cam1.start()

    # 양쪽 첫 프레임 잡힐 때까지 대기
    for _ in range(80):
        if all((c.latest()[0] is not None or c.dead) for c in (cam0, cam1)):
            break
        time.sleep(0.1)
    if cam0.dead or cam1.dead:
        print("[error] 카메라 중 하나라도 dead -> dual 추론 불가, 종료")
        cam0.stop(); cam1.stop()
        return

    # 첫 실제 프레임으로 sanity check: 좌표가 화면 안에 떨어지는지 확인.
    f0, _ = cam0.latest()
    f1, _ = cam1.latest()
    H, W = f0.shape[:2]
    with torch.no_grad():
        x0 = preprocess(f0, transform, device)
        x1 = preprocess(f1, transform, device)
        t0 = time.perf_counter()
        pred = model(x0, x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        first_ms = (time.perf_counter() - t0) * 1000
    nx0, ny0, nx1, ny1 = pred.cpu().numpy()[0].tolist()
    px0, py0 = denormalize_xy(nx0, ny0, W, H)
    px1, py1 = denormalize_xy(nx1, ny1, W, H)
    print(f"sanity: frame={W}x{H}, infer={first_ms:.1f}ms, "
          f"pred cam0=({px0},{py0}) cam1=({px1},{py1})")
    sanity_steer, sanity_scale = predictions_to_steer(px0, py0, px1, py1, W, H)
    print(f"sanity: init steer={sanity_steer:+.2f}  speed_scale={sanity_scale:.2f}"
          f"  (PIVOT_K={PIVOT_K}, SLOW_K={SLOW_K})")

    rover = RoverSerial(ROVER_PORT, ROVER_BAUD)
    infer_state = InferenceState()
    infer_worker = InferenceWorker(cam0, cam1, model, transform,
                                   denormalize_xy, device, infer_state)
    ctrl_worker = ControlWorker(rover, infer_state)
    infer_worker.start()
    ctrl_worker.start()

    # Ctrl+C 핸들러: 워커 멈추고 wheels=0 보장
    stop_evt = threading.Event()

    def _sigint(_sig, _frm):
        stop_evt.set()
    signal.signal(signal.SIGINT, _sigint)

    print("주행 시작. Ctrl+C 로 종료.")
    last_print = 0.0
    try:
        while not stop_evt.is_set():
            time.sleep(1.0 / max(PRINT_HZ, 0.1))
            now = time.time()
            if now - last_print < 1.0 / PRINT_HZ:
                continue
            last_print = now

            steer, speed_scale, ts, pred_px = infer_state.get()
            age = (now - ts) * 1000 if ts > 0 else -1
            inf_ms = (float(np.mean(infer_worker.infer_ms[-30:]))
                      if infer_worker.infer_ms else 0.0)
            print(f"steer={steer:+.2f}  spd_scale={speed_scale:.2f}  "
                  f"pred_age={age:5.0f}ms  inf~{inf_ms:5.1f}ms  pred_px={pred_px}")

            if SHOW_PREVIEW:
                f0, _ = cam0.latest()
                f1, _ = cam1.latest()
                if f0 is not None and f1 is not None:
                    cv2.imshow("road_following",
                               draw_overlay(f0.copy(), f1.copy(), pred_px, steer))
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        print("\n종료 중...")
        ctrl_worker.stop()
        infer_worker.stop()
        cam0.stop(); cam1.stop()
        rover.close()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
