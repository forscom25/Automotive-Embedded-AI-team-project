"""키보드 제어 + 듀얼 CSI 카메라 녹화.

데이터 수집용 미니멀 스크립트. 추론/오버레이/웹 UI 없음.

조작:
  W / S      전/후진 (속도 누적)
  A / D      좌/우 조향 (조향 누적)
  스페이스   속도/조향 0 리셋
  R          녹화 시작/정지 (토글)
  Q          종료

녹화 파일:
  dataset/videos/record_cam0_<timestamp>.mp4
  dataset/videos/record_cam1_<timestamp>.mp4

실행:
  $ python3 control/record_keyboard_dual.py
"""

import datetime
import json
import os
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import cv2
import serial
from jetcam.csi_camera import CSICamera
from pynput import keyboard

from control.steer_math import clip, compute_LR, WheelConfig


# ==================== 사용자 편집 영역 ====================

ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200

# drive_web 과 동일 (INVERT_CONTROLS=True 환경에서 자연스럽게 W=전진)
INVERT_CONTROLS = True

CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2
CAPTURE_FPS = 30
OUT_W = CAPTURE_WIDTH // DOWNSAMPLE  # 640
OUT_H = CAPTURE_HEIGHT // DOWNSAMPLE  # 360
OUT_FPS = 30  # 녹화 mp4 framerate (실제 캡처와 일치)

VIDEO_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")

# 조향 / 속도 — autodrive 와 동일
MAX_SPEED = 0.20
MAX_STEER = 1.0
STEP_SPEED = 0.02
STEP_STEER = 0.10

# 휠 분배 — autodrive 와 동일 (CORNER_GAIN=1.0, PIVOT_SPEED=0.35, DEADZONE=0.05)
WHEEL_CFG = WheelConfig(
    max_speed=MAX_SPEED,
    max_steer=MAX_STEER,
    wheel_max=0.35,
    pivot_speed=0.35,
    pivot_deadzone=0.05,
    steer_trim=-0.08,
    corner_gain=1.0,
)

CONTROL_HZ = 20  # 제어 루프 주기

# ==========================================================


class RoverSerial:
    def __init__(self, port, baud):
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}")
            print("[rover] 모터 제어 비활성. 녹화만 진행합니다.")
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


class CamWorker(threading.Thread):
    def __init__(self, device_id):
        super().__init__(daemon=True)
        self.device_id = device_id
        self.cam = None
        self.bgr = None
        self.dead = False
        self._stop = False
        self.lock = threading.Lock()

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
            print(f"[cam{dev}] OK shape={first.shape}")
        except Exception as e:
            print(f"[cam{dev}] 열기 실패: {e}")
            self.dead = True
            return

        while not self._stop:
            try:
                rgb = self.cam.read()
                if rgb is None:
                    continue
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if (bgr.shape[1], bgr.shape[0]) != (OUT_W, OUT_H):
                    bgr = cv2.resize(bgr, (OUT_W, OUT_H))
                with self.lock:
                    self.bgr = bgr
            except Exception as e:
                print(f"[cam{dev}] read err: {e}")
                time.sleep(0.01)

    def get(self):
        with self.lock:
            return None if self.bgr is None else self.bgr.copy()

    def stop(self):
        self._stop = True


class Recorder:
    def __init__(self):
        self.writers = {0: None, 1: None}
        self.paths = {0: None, 1: None}
        self.counts = {0: 0, 1: 0}
        self.recording = False
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            if self.recording:
                return
            os.makedirs(VIDEO_DIR, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            for dev in (0, 1):
                p = os.path.join(VIDEO_DIR, f"record_cam{dev}_{ts}.mp4")
                w = cv2.VideoWriter(p, fourcc, OUT_FPS, (OUT_W, OUT_H))
                if not w.isOpened():
                    print(f"[record] VideoWriter 실패: {p}")
                    for ww in self.writers.values():
                        if ww is not None:
                            ww.release()
                    self.writers = {0: None, 1: None}
                    return
                self.writers[dev] = w
                self.paths[dev] = p
                self.counts[dev] = 0
            self.recording = True
            print(f"[record] 시작 ts={ts}")

    def stop(self):
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            writers = list(self.writers.values())
            paths = dict(self.paths)
            counts = dict(self.counts)
            self.writers = {0: None, 1: None}
        for w in writers:
            if w is not None:
                try:
                    w.release()
                except Exception:
                    pass
        for dev in (0, 1):
            print(f"[record] 종료 cam{dev}: {paths[dev]} ({counts[dev]} frames)")

    def write(self, dev, bgr):
        with self.lock:
            if not self.recording or self.writers[dev] is None:
                return
            self.writers[dev].write(bgr)
            self.counts[dev] += 1

    def toggle(self):
        if self.recording:
            self.stop()
        else:
            self.start()


class KeyState:
    def __init__(self):
        self.pressed = set()
        self.want_quit = False
        self.want_toggle_record = False
        self.want_reset = False
        self.lock = threading.Lock()

    def on_press(self, key):
        try:
            ch = key.char.lower()
        except AttributeError:
            if key == keyboard.Key.space:
                ch = "space"
            else:
                return
        with self.lock:
            self.pressed.add(ch)
            if ch == "q":
                self.want_quit = True
            elif ch == "r":
                self.want_toggle_record = True
            elif ch == "space":
                self.want_reset = True

    def on_release(self, key):
        try:
            ch = key.char.lower()
        except AttributeError:
            if key == keyboard.Key.space:
                ch = "space"
            else:
                return
        with self.lock:
            self.pressed.discard(ch)

    def snapshot(self):
        with self.lock:
            keys = set(self.pressed)
            tr = self.want_toggle_record
            self.want_toggle_record = False
            rst = self.want_reset
            self.want_reset = False
            q = self.want_quit
            return keys, tr, rst, q


def main():
    print("=" * 60)
    print("키보드 듀얼 캠 녹화")
    print("  W/S 전/후진  A/D 좌/우 조향  SPACE 리셋  R 녹화 토글  Q 종료")
    print("=" * 60)

    rover = RoverSerial(ROVER_PORT, ROVER_BAUD)

    cam0 = CamWorker(0); cam1 = CamWorker(1)
    cam0.start(); cam1.start()
    # 카메라 열릴 시간
    time.sleep(2.0)
    if cam0.dead and cam1.dead:
        print("[fatal] 양쪽 카메라 모두 열기 실패")
        rover.close()
        return

    rec = Recorder()
    key_state = KeyState()
    listener = keyboard.Listener(
        on_press=key_state.on_press,
        on_release=key_state.on_release,
    )
    listener.start()

    speed = 0.0
    steer = 0.0
    period = 1.0 / CONTROL_HZ
    last_status = 0.0
    record_frame_counter = 0
    capture_interval = 1.0 / OUT_FPS
    last_capture = 0.0

    try:
        while True:
            t0 = time.time()
            keys, toggle_rec, reset, quit_now = key_state.snapshot()
            if quit_now:
                break
            if toggle_rec:
                rec.toggle()
            if reset:
                speed = 0.0
                steer = 0.0

            # 속도 업데이트
            if "w" in keys:
                speed += STEP_SPEED
            elif "s" in keys:
                speed -= STEP_SPEED
            else:
                speed *= 0.85  # 자연 감속
            speed = clip(speed, MAX_SPEED)

            # 조향 업데이트
            if "a" in keys:
                steer -= STEP_STEER
            elif "d" in keys:
                steer += STEP_STEER
            else:
                steer *= 0.5  # 자연 복귀
            steer = clip(steer, MAX_STEER)

            # 휠 명령
            applied_steer = -steer if INVERT_CONTROLS else steer
            applied_speed = -speed if INVERT_CONTROLS else speed
            L, R = compute_LR(applied_steer, applied_speed, WHEEL_CFG)
            rover.set_wheels(L, R)

            # 녹화 — 캡처 FPS 매칭
            now = time.time()
            if rec.recording and (now - last_capture) >= capture_interval:
                last_capture = now
                f0 = cam0.get(); f1 = cam1.get()
                if f0 is not None: rec.write(0, f0)
                if f1 is not None: rec.write(1, f1)

            # 상태 1초마다
            if now - last_status >= 1.0:
                last_status = now
                status = "REC" if rec.recording else "---"
                print(f"[{status}] speed={speed:+.2f} steer={steer:+.2f} "
                      f"L={L:+.2f} R={R:+.2f} cam0_f={rec.counts[0]} cam1_f={rec.counts[1]}")

            dt = time.time() - t0
            if dt < period:
                time.sleep(period - dt)

    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        print("종료 중...")
        if rec.recording:
            rec.stop()
        cam0.stop(); cam1.stop()
        listener.stop()
        time.sleep(0.2)
        rover.close()
        print("종료 완료")


if __name__ == "__main__":
    main()
