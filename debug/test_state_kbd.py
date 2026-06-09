"""
키보드 주행 + YOLO 표지판 인식 + DriveStateMachine 전이 확인용 테스트 (Web UI).

drive_web.py 패턴을 따라 SSH 평문 세션에서도 WASD hold 와 라이브 뷰가 동작.

브라우저에서 http://192.168.0.42:8081/ 접속:
  - cam0 영상 + YOLO 박스 오버레이
  - WASD = 주행 (브라우저 keydown/keyup 으로 정확한 hold 감지)
  - SPACE = 비상 정지
  - 현재 FSM state / 최근 detection 실시간 표시
  - 모터 명령은 상태와 무관하게 키보드 그대로 송신 (FSM 전이만 확인 목적)

실행:
  $ python3 project/test_state_kbd.py --weights project/bestlr.pt --conf 0.5
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, ROVER_DIR)                        # jetcam
sys.path.insert(0, os.path.join(ROVER_DIR, "examples"))  # base_ctrl

import cv2  # noqa: E402
import serial  # noqa: E402
from jetcam.csi_camera import CSICamera  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from perception.drive_state_machine import DriveStateMachine, Perception, Sign  # noqa: E402
from perception.traffic_light_hsv import classify_bbox  # noqa: E402


# ============================================================
# 설정
# ============================================================

CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2
CAPTURE_FPS = 30
OUT_W = CAPTURE_WIDTH // DOWNSAMPLE
OUT_H = CAPTURE_HEIGHT // DOWNSAMPLE
JPEG_QUALITY = 70
PORT = 8081

ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200

MAX_STEER = 1.0
MAX_SPEED = 0.2
CONTROL_TIMEOUT_S = 0.5
SEND_PERIOD_S = 0.05

# best.pt 6 클래스: car, pedestrian, stop, traffic, turn_left, turn_right
# 신호등은 단일 'traffic' 클래스로 학습하고 적/녹은 HSV 후처리로 판별.
# 'car' 는 Sign 으로 다루지 않고 npc_bbox 채널로 별도 전달 (회전교차로 진입 yield 전용).
NAME_TO_SIGN = {
    "turn_left":  Sign.TURN_LEFT,
    "turn_right": Sign.TURN_RIGHT,
    "stop":       Sign.STOP,
    "pedestrian": Sign.PEDESTRIAN,
    # 'traffic' 은 HSV 판별 후 'traffic_red'/'traffic_green' 으로 변환되어 들어옴
    "traffic_red":   Sign.TRAFFIC_RED,
    "traffic_green": Sign.TRAFFIC_GREEN,
}
STICKY_FRAMES = 2  # 같은 클래스 N프레임 연속 시 trigger


# ============================================================
# Rover Serial
# ============================================================

class RoverSerial:
    def __init__(self, port, baud, enabled=True):
        if not enabled:
            print("[rover] --no-motor: 휠 명령 송신 비활성")
            self.ser = None
            self.ok = False
            return
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}")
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


def clip(v, lim):
    return max(min(v, lim), -lim)


def compute_LR(steer, speed):
    """좌우 휠 분배.

    이 로버는 (1) {L>0, R>0} = 전진 (2) 'a' = 좌회전 이 되도록 다음 규칙:
      - 부호 뒤집기 없음 (W -> 양수 speed -> 양수 L/R 그대로 송신)
      - steer 양/음 매핑: steer > 0 일 때 우회전(L 빠르게/R 느리게) 가 되어야 하므로
        left_ratio = 1+steer, right_ratio = 1-steer (drive_web.py 와 반대 방향)
    """
    s = clip(steer, MAX_STEER)
    v = clip(speed, MAX_STEER)
    base = abs(v)
    left_ratio = max(0.0, 1.0 + s)
    right_ratio = max(0.0, 1.0 - s)
    L = clip(base * left_ratio, MAX_SPEED)
    R = clip(base * right_ratio, MAX_SPEED)
    if speed < 0:
        L, R = -L, -R
    return L, R


# ============================================================
# 공유 상태
# ============================================================

class State:
    def __init__(self):
        self.lock = threading.Lock()
        # 제어
        self.target_steer = 0.0
        self.target_speed = 0.0
        self.last_control_time = 0.0
        # 카메라 (raw BGR + 어노테이션 JPEG)
        self.latest_bgr = None
        self.annotated_jpeg = None
        # FSM
        self.fsm_state_name = "LANE_FOLLOWING"
        self.last_sign_name = "NONE"
        self.last_sign_conf = 0.0

    def update_control(self, steer, speed):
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

    def set_bgr(self, bgr):
        with self.lock:
            self.latest_bgr = bgr

    def get_bgr(self):
        with self.lock:
            return self.latest_bgr

    def set_annotated_jpeg(self, b):
        with self.lock:
            self.annotated_jpeg = b

    def get_annotated_jpeg(self):
        with self.lock:
            return self.annotated_jpeg

    def set_fsm(self, state_name, sign_name, conf):
        with self.lock:
            self.fsm_state_name = state_name
            self.last_sign_name = sign_name
            self.last_sign_conf = conf

    def get_fsm(self):
        with self.lock:
            return self.fsm_state_name, self.last_sign_name, self.last_sign_conf


state = State()
rover = None


# ============================================================
# 카메라 워커 (cam0 only)
# ============================================================

class CameraWorker(threading.Thread):
    def __init__(self, device_id=0):
        super().__init__(daemon=True)
        self.device_id = device_id
        self._stop = False
        self.dead = False

    def run(self):
        try:
            cam = CSICamera(
                capture_device=self.device_id,
                capture_width=CAPTURE_WIDTH,
                capture_height=CAPTURE_HEIGHT,
                downsample=DOWNSAMPLE,
                capture_fps=CAPTURE_FPS,
            )
            first = cam.read()
            if first is None:
                raise RuntimeError("첫 프레임 None")
            print(f"[cam{self.device_id}] OK shape={first.shape}")
        except Exception as e:
            print(f"[cam{self.device_id}] 열기 실패: {e}")
            self.dead = True
            return

        while not self._stop:
            rgb = cam.read()
            if rgb is None:
                continue
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if (bgr.shape[1], bgr.shape[0]) != (OUT_W, OUT_H):
                bgr = cv2.resize(bgr, (OUT_W, OUT_H))
            state.set_bgr(bgr)

    def stop(self):
        self._stop = True


# ============================================================
# 추론 + FSM 워커
# ============================================================

class InferenceWorker(threading.Thread):
    """latest BGR → YOLO → 박스 오버레이 + FSM tick. JPEG 인코딩까지 책임.

    YOLO 가 CPU/GPU 를 다 먹으면 HTTP 응답이 밀려서 키보드가 끊기므로
    infer_hz 로 추론 빈도 제한 (기본 8Hz). FSM 상태 머신 응답성에는 충분.
    """

    def __init__(self, model, conf_thresh, imgsz, infer_hz=8.0):
        super().__init__(daemon=True)
        self.model = model
        self.names = model.names
        self.conf = conf_thresh
        self.imgsz = imgsz
        self.infer_period = 1.0 / max(0.5, infer_hz)
        self._stop = False
        self.fsm = DriveStateMachine(log=True)
        self._sticky_name = None
        self._sticky_count = 0

    def _sticky_update(self, name):
        if name != self._sticky_name:
            self._sticky_name = name
            self._sticky_count = 1
        else:
            self._sticky_count += 1
        return self._sticky_count >= STICKY_FRAMES

    def run(self):
        model = self.model
        names = self.names

        last_t = 0.0
        while not self._stop:
            bgr = state.get_bgr()
            if bgr is None:
                time.sleep(0.02)
                continue

            now = time.time()
            wait = self.infer_period - (now - last_t)
            if wait > 0:
                time.sleep(min(wait, 0.05))
                continue
            last_t = time.time()

            try:
                results = model.predict(
                    bgr, imgsz=self.imgsz, conf=self.conf, verbose=False
                )
            except Exception as e:
                print(f"[infer] predict 실패: {e}")
                time.sleep(0.1)
                continue

            r = results[0]
            boxes = r.boxes

            # Sign 후보 (car 제외) 중 최고 conf 1개 + NPC car 중 bbox 가장 큰 것 1개
            top_name = None
            top_conf = 0.0
            top_bbox = None
            npc_bbox = None
            npc_area = 0.0
            if boxes is not None and len(boxes) > 0:
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                xyxy = boxes.xyxy.cpu().numpy()
                for i in range(len(boxes)):
                    name = names.get(int(clss[i]), str(clss[i]))
                    x1, y1, x2, y2 = xyxy[i]
                    if name == "car":
                        area = float((x2 - x1) * (y2 - y1))
                        if area > npc_area:
                            npc_area = area
                            npc_bbox = (float(x1), float(y1),
                                        float(x2), float(y2))
                    else:
                        c = float(confs[i])
                        if c > top_conf:
                            top_conf = c
                            top_name = name
                            top_bbox = xyxy[i]

            # 'traffic' 단일 클래스 → HSV 후처리로 red/green 분리
            traffic_color = None
            if top_name == "traffic" and top_bbox is not None:
                traffic_color = classify_bbox(bgr, top_bbox)
                if traffic_color.is_red:
                    top_name = "traffic_red"
                elif traffic_color.is_green:
                    top_name = "traffic_green"
                # color == "unknown" 이면 top_name = "traffic" 유지 → Sign.NONE

            # sticky 필터
            stable = self._sticky_update(top_name)
            sign = NAME_TO_SIGN.get(top_name, Sign.NONE) if stable and top_name else Sign.NONE
            conf = top_conf if sign != Sign.NONE else 0.0

            sign_bbox = None
            if top_bbox is not None and sign != Sign.NONE:
                x1, y1, x2, y2 = top_bbox
                sign_bbox = (float(x1), float(y1), float(x2), float(y2))

            # FSM tick
            p = Perception(
                detected_sign=sign,
                sign_confidence=conf,
                sign_bbox=sign_bbox,
                npc_bbox=npc_bbox,
                npc_area=npc_area,
            )
            cur_state = self.fsm.tick(p)

            sign_disp = top_name if top_name else "NONE"
            state.set_fsm(cur_state.name, sign_disp, top_conf)

            # 어노테이션 그리기
            try:
                vis = r.plot()  # BGR, 박스 + 라벨 그려진 이미지
            except Exception:
                vis = bgr.copy()

            # FSM 상태 글자 오버레이
            text = f"{cur_state.name}  sign={sign_disp}({top_conf:.2f})"
            if traffic_color is not None:
                text += (f"  hsv R={traffic_color.red_ratio:.2f} "
                         f"G={traffic_color.green_ratio:.2f}")
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(
                vis, text, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 220, 50), 1, cv2.LINE_AA,
            )

            ok, buf = cv2.imencode(
                ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if ok:
                state.set_annotated_jpeg(buf.tobytes())

    def stop(self):
        self._stop = True


# ============================================================
# Rover 송신 워커
# ============================================================

class RoverWorker(threading.Thread):
    def __init__(self, rover):
        super().__init__(daemon=True)
        self.rover = rover
        self._stop = False

    def run(self):
        while not self._stop:
            steer, speed = state.get_control()
            L, R = compute_LR(steer, speed)
            self.rover.set_wheels(L, R)
            time.sleep(SEND_PERIOD_S)

    def stop(self):
        self._stop = True


# ============================================================
# HTTP
# ============================================================

INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>FSM Test - Drive + YOLO</title>
<style>
  body { background:#0f0f0f; color:#eee; font-family: monospace; margin:0; padding:8px; }
  h2 { margin: 4px 0 8px 0; font-weight: normal; }
  .cam { width: 100%; max-width: 800px; border: 1px solid #333; display:block; }
  #status { padding: 10px 12px; background: #1a1a1a; margin-top: 8px; font-size: 14px; }
  #fsm { padding: 10px 12px; background: #102030; margin-top: 8px; font-size: 16px; font-weight: bold; }
  button { padding: 10px 20px; font-size: 14px; margin: 4px 4px 4px 0;
           background: #1f6feb; color: white; border: none; border-radius: 6px;
           cursor: pointer; }
  .keys { display: grid; grid-template-columns: repeat(3, 56px); gap: 4px; margin-top: 10px; }
  .key { padding: 14px 0; text-align: center; background: #1c1c1c; border-radius: 6px; user-select: none; font-size: 13px; }
  .key.active { background: #1f6feb; color: white; }
  .help { font-size: 12px; color: #888; margin-top: 12px; }
</style></head>
<body>
<h2>FSM Test <span style="color:#888;font-size:13px">(키 입력하려면 페이지를 한 번 클릭)</span></h2>
<img class="cam" src="/stream" alt="cam0" />
<div id="fsm">FSM: ---</div>
<div id="status">connecting...</div>
<div>
  <button onclick="emergencyStop()">■ Emergency Stop</button>
</div>
<div class="keys">
  <div></div><div class="key" id="key-w">W</div><div></div>
  <div class="key" id="key-a">A</div><div class="key" id="key-s">S</div><div class="key" id="key-d">D</div>
  <div></div><div class="key" id="key- ">SPACE</div><div></div>
</div>
<p class="help">
  W/S = 전/후진, A/D = 좌/우 조향, SPACE = 즉시 정지.
  키 hold 인식. 손 떼면 자동 감쇠. 0.5초 통신 끊기면 서버가 자동 정지.
</p>

<script>
const keys = new Set();
let steer = 0, speed = 0;

const STEP_SPEED = 0.02, STEP_STEER = 0.5;
const MAX_SPEED = 0.2,  MAX_STEER = 1.0;
const SPEED_DECAY = 0.955, STEER_DECAY = 0.72;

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
    case 'Space':                   return ' ';
  }
  return null;
}

document.addEventListener('keydown', e => {
  const k = normalizeKey(e);
  if (k !== null) { keys.add(k); e.preventDefault(); updateKeyVis(); }
});
document.addEventListener('keyup', e => {
  const k = normalizeKey(e);
  if (k !== null) { keys.delete(k); updateKeyVis(); }
});
window.addEventListener('blur', () => { keys.clear(); updateKeyVis(); });

function clipv(v, lim) { return Math.max(-lim, Math.min(lim, v)); }

setInterval(() => {
  if (keys.has(' ')) { steer = 0; speed = 0; }
  if (keys.has('w')) speed += STEP_SPEED;
  else if (keys.has('s')) speed -= STEP_SPEED;
  else speed *= SPEED_DECAY;
  if (keys.has('a')) steer -= STEP_STEER;
  else if (keys.has('d')) steer += STEP_STEER;
  else steer *= STEER_DECAY;
  speed = clipv(speed, MAX_SPEED);
  steer = clipv(steer, MAX_STEER);
  fetch('/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({steer: steer, speed: speed}),
    keepalive: true
  }).catch(() => {});
  document.getElementById('status').textContent =
    `steer=${steer.toFixed(2)}  speed=${speed.toFixed(2)}  keys=[${[...keys].join(',')}]`;
}, 50);

setInterval(async () => {
  try {
    const r = await fetch('/fsm');
    const j = await r.json();
    document.getElementById('fsm').textContent =
      `FSM: ${j.state}  |  sign=${j.sign} (${j.conf.toFixed(2)})`;
  } catch (e) {}
}, 200);

async function emergencyStop() {
  keys.clear();
  steer = 0; speed = 0;
  updateKeyVis();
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
        if self.path == "/stream":
            self._stream()
            return
        if self.path == "/fsm":
            s, sign, conf = state.get_fsm()
            self._json({"state": s, "sign": sign, "conf": conf})
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/control":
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
            return
        self.send_error(404)

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self):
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
                jpeg = state.get_annotated_jpeg()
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


# ============================================================
# main
# ============================================================

def default_weights():
    """가중치 자동 선택: best > bestlr (engine 우선, 없으면 pt)."""
    weights_dir = os.path.join(PROJECT_DIR, "weights")
    for nm in ("best.engine", "best.pt", "bestlr.engine", "bestlr.pt"):
        p = os.path.join(weights_dir, nm)
        if os.path.exists(p):
            return p
    return os.path.join(weights_dir, "best.pt")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=default_weights(),
                   help="YOLO 가중치. .engine(TRT) 우선, 없으면 .pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640,
                   help="YOLO 입력 크기. .engine 은 export 때 값과 동일해야 함")
    p.add_argument("--infer-hz", type=float, default=15.0,
                   help="YOLO 추론 빈도(Hz). .engine 쓰면 높여도 OK")
    p.add_argument("--cam", type=int, default=0)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--no-motor", action="store_true",
                   help="휠 명령 송신 안 함 (FSM 전이만 확인, test_fsm_only 대체)")
    return p.parse_args()


def main():
    global rover
    args = parse_args()

    if not os.path.exists(args.weights):
        print(f"[error] 가중치 없음: {args.weights}")
        return

    print("== FSM Test (Web) ==")
    # YOLO 는 메인 스레드에서 먼저 로드 (CUDA 컨텍스트 선점)
    # — 워커 스레드에서 로드하면 jetcam(GStreamer+CUDA) 과 충돌해 abort 됨
    print(f"[load] {args.weights}")
    model = YOLO(args.weights)
    print(f"[load] classes: {model.names}")
    # warmup (메인에서 한 번 돌려 CUDA kernel 컴파일 강제)
    import numpy as np
    _ = model.predict(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8),
                      imgsz=args.imgsz, verbose=False)

    cam = CameraWorker(args.cam)
    cam.start()
    for _ in range(80):
        if state.get_bgr() is not None or cam.dead:
            break
        time.sleep(0.1)
    if cam.dead:
        print("카메라 사용 불가.")
        return

    infer = InferenceWorker(model, args.conf, args.imgsz, args.infer_hz)
    infer.start()

    rover = RoverSerial(ROVER_PORT, ROVER_BAUD, enabled=not args.no_motor)
    rover_worker = RoverWorker(rover)
    rover_worker.start()

    print()
    print(f"브라우저 접속:  http://<jetson-ip>:{args.port}/")
    print("종료: Ctrl+C")
    print()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료 중...")
    finally:
        cam.stop()
        infer.stop()
        rover_worker.stop()
        rover.close()
        server.server_close()


if __name__ == "__main__":
    main()
