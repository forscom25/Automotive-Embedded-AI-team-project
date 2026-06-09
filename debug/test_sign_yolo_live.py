"""
좌/우 표지판 YOLOv8 detection 실시간 테스트.

목적:
  Colab에서 학습해 가져온 best.pt 가 CSI 카메라(cam0) 라이브 영상에서
  '좌 화살표' / '우 화살표' 표지판을 잘 구분하는지 빠르게 확인.

사용:
  $ python3 project/test_sign_yolo_live.py \
        --weights project/models_v1/best.pt --conf 0.4 --show

  웹에서 확인:
  $ python3 project/test_sign_yolo_live.py --weights project/best.pt --conf 0.4 --web
  브라우저: http://<jetson-ip>:8082/

  웹에서 키보드 주행까지 함께 확인:
  $ python3 project/test_sign_yolo_live.py --weights project/best.pt --conf 0.4 --drive

선택 인자:
  --weights   가중치 경로 (기본: project/best.pt)
  --conf      신뢰도 임계값 (기본 0.25)
  --iou       NMS IoU 임계값 (기본 0.35, 낮을수록 겹친 박스 억제 강함)
  --only      특정 클래스만 표시/추론 (예: traffic,stop 또는 3,4)
  --persist-ms 웹/저장 표시용 박스 유지 시간 (기본 250ms)
  --imgsz     추론 입력 크기 (기본 640)
  --cam       CSI capture_device 인덱스 (기본 0)
  --show      cv2 창으로 박스 오버레이 표시 (헤드리스면 생략)
  --save      <경로>.mp4 로 결과 영상 저장
  --web       브라우저에서 박스 오버레이 표시
  --port      웹 포트 (기본 8082)
  --drive     웹 키보드 주행 활성화 (WASD/방향키, SPACE 정지)

종료: Ctrl+C 또는 (창에서) q
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)  # jetcam 임포트용

import cv2
import numpy as np
from jetcam.csi_camera import CSICamera
from ultralytics import YOLO

from perception.traffic_light_hsv import classify_bbox

try:
    import serial
except ImportError:
    serial = None


CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2          # -> 640x360 으로 캡처
CAPTURE_FPS = 30
JPEG_QUALITY = 75
DEFAULT_WEB_PORT = 8082

ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200
INVERT_CONTROLS = True
MAX_STEER = 1.0
MAX_SPEED = 0.2
CORNER_GAIN = 1.0
PIVOT_SPEED = 0.35
PIVOT_DEADZONE = 0.05
WHEEL_MAX = 0.35
STEER_TRIM = -0.08
CONTROL_TIMEOUT_S = 0.5
SEND_PERIOD_S = 0.02

CLASS_COLORS = [
    (255, 80, 80),
    (80, 220, 120),
    (80, 160, 255),
    (230, 180, 60),
    (220, 90, 220),
    (80, 220, 220),
    (180, 180, 255),
]


class SharedState:
    def __init__(self):
        self._lock = threading.Lock()
        self.annotated_jpeg = None
        self.status = {
            "detections": [],
            "infer_ms": 0.0,
            "fps": 0.0,
            "weights": "",
            "classes": {},
            "drive_enabled": False,
            "drive_ok": False,
            "steer": 0.0,
            "speed": 0.0,
            "left": 0.0,
            "right": 0.0,
        }
        self.target_steer = 0.0
        self.target_speed = 0.0
        self.last_control_time = 0.0

    def set_frame(self, jpeg):
        with self._lock:
            self.annotated_jpeg = jpeg

    def get_frame(self):
        with self._lock:
            return self.annotated_jpeg

    def set_status(self, **kwargs):
        with self._lock:
            self.status.update(kwargs)

    def get_status(self):
        with self._lock:
            return dict(self.status)

    def update_control(self, steer, speed):
        if INVERT_CONTROLS:
            steer = -steer
            speed = -speed
        with self._lock:
            self.target_steer = clip(steer, MAX_STEER)
            self.target_speed = clip(speed, MAX_SPEED)
            self.last_control_time = time.time()
            self.status["steer"] = self.target_steer
            self.status["speed"] = self.target_speed

    def get_control(self):
        with self._lock:
            steer = self.target_steer
            speed = self.target_speed
            last_control_time = self.last_control_time
        if time.time() - last_control_time > CONTROL_TIMEOUT_S:
            return 0.0, 0.0
        return steer, speed

    def set_wheels(self, left, right):
        with self._lock:
            self.status["left"] = float(left)
            self.status["right"] = float(right)


web_state = SharedState()


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Sign YOLO Live</title>
<style>
  body { margin:0; padding:10px; background:#101214; color:#e8eef2; font-family:monospace; }
  h2 { margin:0 0 8px; font-weight:normal; font-size:20px; }
  .cam { width:100%; max-width:960px; display:block; border:1px solid #30363d; background:#050505; }
  .panel { max-width:936px; margin-top:8px; padding:10px 12px; background:#182027; font-size:14px; line-height:1.5; }
  .muted { color:#9aa4ad; }
  button { padding:9px 16px; margin:6px 6px 0 0; border:0; border-radius:6px; background:#1f6feb; color:white; font-family:monospace; cursor:pointer; }
  .keys { display:grid; grid-template-columns:repeat(3,56px); gap:4px; margin-top:10px; }
  .key { padding:13px 0; text-align:center; background:#252b31; border-radius:6px; user-select:none; }
  .key.active { background:#1f6feb; color:#fff; }
  .warn { color:#ffcf66; }
</style></head>
<body>
<h2>Sign YOLO Live <span class="muted">cam stream + bounding boxes + keyboard drive</span></h2>
<img class="cam" src="/stream" alt="camera stream">
<div id="drive" class="panel">drive connecting...</div>
<div>
  <button onclick="emergencyStop()">Emergency Stop</button>
</div>
<div class="keys">
  <div></div><div class="key" id="key-w">W</div><div></div>
  <div class="key" id="key-a">A</div><div class="key" id="key-s">S</div><div class="key" id="key-d">D</div>
  <div></div><div class="key" id="key- ">SPACE</div><div></div>
</div>
<div id="status" class="panel">connecting...</div>
<script>
const keys = new Set();
let steer = 0, speed = 0;
const MAX_SPEED = 0.2;
const MAX_STEER = 0.8;

function normalizeKey(e) {
  switch (e.code) {
    case 'KeyW': case 'ArrowUp': return 'w';
    case 'KeyS': case 'ArrowDown': return 's';
    case 'KeyA': case 'ArrowLeft': return 'a';
    case 'KeyD': case 'ArrowRight': return 'd';
    case 'Space': return ' ';
  }
  return null;
}

function updateKeyVis() {
  ['w','a','s','d',' '].forEach(k => {
    const el = document.getElementById('key-' + k);
    if (el) el.classList.toggle('active', keys.has(k));
  });
}

function recomputeTargets() {
  if (keys.has(' ')) { steer = 0; speed = 0; return; }
  if (keys.has('w') && !keys.has('s')) speed = MAX_SPEED;
  else if (keys.has('s') && !keys.has('w')) speed = -MAX_SPEED;
  else speed = 0;
  if (keys.has('a') && !keys.has('d')) steer = -MAX_STEER;
  else if (keys.has('d') && !keys.has('a')) steer = MAX_STEER;
  else steer = 0;
}

let inflightControl = null;
function sendControl() {
  if (inflightControl) inflightControl.abort();
  const ac = new AbortController();
  inflightControl = ac;
  fetch('/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({steer: steer, speed: speed}),
    signal: ac.signal,
  }).catch(() => {}).finally(() => {
    if (inflightControl === ac) inflightControl = null;
  });
}

document.addEventListener('keydown', e => {
  const k = normalizeKey(e);
  if (k !== null) {
    e.preventDefault();
    if (!keys.has(k)) {
      keys.add(k);
      recomputeTargets();
      sendControl();
      updateKeyVis();
    }
  }
});
document.addEventListener('keyup', e => {
  const k = normalizeKey(e);
  if (k !== null) {
    e.preventDefault();
    keys.delete(k);
    recomputeTargets();
    sendControl();
    updateKeyVis();
  }
});
window.addEventListener('blur', () => {
  keys.clear();
  recomputeTargets();
  sendControl();
  updateKeyVis();
});

async function refreshStatus() {
  try {
    const r = await fetch('/status');
    const j = await r.json();
    const det = j.detections.length
      ? j.detections.map(d => `${d.name} ${d.conf.toFixed(2)} [${d.xyxy.map(v => Math.round(v)).join(',')}]`).join('<br>')
      : '(no detection)';
    document.getElementById('status').innerHTML =
      `weights=${j.weights}<br>` +
      `infer=${j.infer_ms.toFixed(1)}ms fps~${j.fps.toFixed(1)}<br>` +
      det;
    const driveState = j.drive_enabled
      ? (j.drive_ok ? 'ENABLED' : 'SERIAL ERROR')
      : 'DISABLED (run with --drive)';
    document.getElementById('drive').innerHTML =
      `drive=${driveState}<br>` +
      `steer=${j.steer.toFixed(2)} speed=${j.speed.toFixed(2)} ` +
      `L=${j.left.toFixed(2)} R=${j.right.toFixed(2)} keys=[${[...keys].join(',')}]`;
  } catch (e) {
    document.getElementById('status').textContent = 'status disconnected';
    document.getElementById('drive').textContent = 'drive disconnected';
  }
}
setInterval(refreshStatus, 250);
refreshStatus();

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


class WebHandler(BaseHTTPRequestHandler):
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
        if self.path == "/status":
            import json
            body = json.dumps(web_state.get_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/control":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                web_state.update_control(
                    float(data.get("steer", 0.0)),
                    float(data.get("speed", 0.0)),
                )
                self._json({"ok": True})
            except Exception as e:
                self._json({"ok": False, "error": str(e)})
            return
        self.send_error(404)

    def _json(self, obj):
        body = json.dumps(obj).encode("utf-8")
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
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.end_headers()
        try:
            last_sent = None
            while True:
                jpeg = web_state.get_frame()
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


def start_web_server(port):
    server = ThreadingHTTPServer(("0.0.0.0", port), WebHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


COLOR_OVERRIDE = {
    "red":   (60, 60, 235),     # BGR
    "green": (60, 220, 80),
    "unknown": (160, 160, 160),
}


def draw_detections(frame, detections):
    vis = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        cls_id = int(det["cls"])
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        label = f"{det['name']} {det['conf']:.2f}"
        # 'traffic' 검출은 HSV 색 판별 결과 + 비율을 라벨에 노출
        if det.get("name") == "traffic" and "color" in det:
            color = COLOR_OVERRIDE.get(det["color"], color)
            label = (f"traffic[{det['color']}] {det['conf']:.2f} "
                     f"R={det['red_ratio']:.2f} G={det['green_ratio']:.2f}")

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_y1 = max(0, y1 - th - baseline - 4)
        label_y2 = max(th + baseline + 4, y1)
        cv2.rectangle(vis, (x1, label_y1), (x1 + tw + 6, label_y2), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 3, label_y2 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return vis


def parse_class_filter(value, names):
    if not value:
        return None
    name_to_id = {str(v): int(k) for k, v in names.items()}
    class_ids = []
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        if item.isdigit():
            class_ids.append(int(item))
        elif item in name_to_id:
            class_ids.append(name_to_id[item])
        else:
            known = ", ".join(str(v) for _, v in sorted(names.items()))
            raise ValueError(f"알 수 없는 클래스 '{item}'. 사용 가능: {known}")
    return class_ids or None


def clip(v, lim):
    return max(min(v, lim), -lim)


def compute_lr(steer, speed):
    v = clip(speed, MAX_SPEED)
    if abs(v) < PIVOT_DEADZONE:
        s = clip(steer, MAX_STEER)
        left = clip(-s * PIVOT_SPEED, WHEEL_MAX)
        right = clip(+s * PIVOT_SPEED, WHEEL_MAX)
    else:
        s = clip(steer + STEER_TRIM, MAX_STEER)
        left = clip(-v * (1.0 - s * CORNER_GAIN), WHEEL_MAX)
        right = clip(-v * (1.0 + s * CORNER_GAIN), WHEEL_MAX)
    return left, right


class RoverSerial:
    def __init__(self, port, baud):
        self.ser = None
        self.ok = False
        if serial is None:
            print("[rover] pyserial 없음: pip install pyserial 필요")
            return
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}")

    def set_wheels(self, left, right):
        if not self.ok:
            return
        try:
            cmd = json.dumps({"T": 1, "L": left, "R": right}) + "\n"
            self.ser.write(cmd.encode("utf-8"))
        except Exception as e:
            print(f"[rover] write 실패, 비활성화: {e}")
            self.ok = False
            web_state.set_status(drive_ok=False)

    def close(self):
        if self.ser is None:
            return
        try:
            self.set_wheels(0.0, 0.0)
            time.sleep(0.05)
            self.ser.close()
        except Exception:
            pass


class RoverWorker(threading.Thread):
    def __init__(self, rover):
        super().__init__(daemon=True)
        self.rover = rover
        self._stop = False

    def run(self):
        while not self._stop:
            steer, speed = web_state.get_control()
            left, right = compute_lr(steer, speed)
            web_state.set_wheels(left, right)
            self.rover.set_wheels(left, right)
            time.sleep(SEND_PERIOD_S)

    def stop(self):
        self._stop = True


class CameraWorker(threading.Thread):
    def __init__(self, device_id):
        super().__init__(daemon=True)
        self.device_id = device_id
        self._stop = False
        self._lock = threading.Lock()
        self._latest_bgr = None
        self._frame_ts = 0.0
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
            with self._lock:
                self._latest_bgr = bgr
                self._frame_ts = time.time()

    def latest(self):
        with self._lock:
            return self._latest_bgr, self._frame_ts

    def stop(self):
        self._stop = True


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=os.path.join(PROJECT_DIR, "weights", "best.engine"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.35,
                   help="NMS IoU 임계값. 낮추면 겹친 중복 박스를 더 강하게 제거")
    p.add_argument("--only", default=None,
                   help="특정 클래스만 테스트. 이름/번호 콤마 구분: traffic,stop 또는 3,4")
    p.add_argument("--persist-ms", type=float, default=250.0,
                   help="웹/저장 표시에서 검출 박스를 이 시간(ms)만큼 유지")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--cam", type=int, default=0)
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", default=None, help="결과 mp4 저장 경로")
    p.add_argument("--web", action="store_true", help="브라우저 MJPEG 스트림으로 박스 확인")
    p.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help="--web HTTP 포트")
    p.add_argument("--drive", action="store_true",
                   help="웹 키보드 주행 활성화. 실제 모터 명령을 보냄")
    p.add_argument("--rover-port", default=ROVER_PORT)
    p.add_argument("--rover-baud", type=int, default=ROVER_BAUD)
    return p.parse_args()


def main():
    args = parse_args()
    if args.drive:
        args.web = True

    if not os.path.exists(args.weights):
        print(f"[error] 가중치 없음: {args.weights}")
        return

    print(f"[load] {args.weights}")
    model = YOLO(args.weights)
    names = model.names
    print(f"[load] classes: {names}")
    try:
        class_filter = parse_class_filter(args.only, names)
    except ValueError as e:
        print(f"[error] {e}")
        return
    if class_filter is not None:
        print(f"[filter] classes={class_filter}")
    web_state.set_status(weights=args.weights, classes=names)

    # CUDA/TensorRT 첫 추론 지연을 시작 전에 한 번 털어낸다.
    try:
        _ = model.predict(
            np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            classes=class_filter,
            verbose=False,
        )
    except Exception as e:
        print(f"[warn] warmup 실패, 계속 진행: {e}")

    cam = CameraWorker(args.cam)
    cam.start()
    for _ in range(80):
        if cam.latest()[0] is not None or cam.dead:
            break
        time.sleep(0.1)
    if cam.dead:
        return

    stop_evt = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())

    writer = None
    server = None
    rover = None
    rover_worker = None
    last_print = 0.0
    last_detections = []
    last_detection_time = 0.0
    n_frames = 0
    t_start = time.time()

    if args.web:
        server = start_web_server(args.port)
        print()
        print(f"브라우저 접속: http://<jetson-ip>:{args.port}/")
        print()

    web_state.set_status(drive_enabled=bool(args.drive), drive_ok=False)
    if args.drive:
        rover = RoverSerial(args.rover_port, args.rover_baud)
        web_state.set_status(drive_ok=rover.ok)
        rover_worker = RoverWorker(rover)
        rover_worker.start()
        print("[drive] WASD/방향키 주행 활성화, SPACE/Emergency Stop 정지")

    try:
        while not stop_evt.is_set():
            frame, ts = cam.latest()
            if frame is None:
                time.sleep(0.005)
                continue

            t0 = time.perf_counter()
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                classes=class_filter,
                verbose=False,
            )
            infer_ms = (time.perf_counter() - t0) * 1000
            n_frames += 1

            r = results[0]
            boxes = r.boxes
            # 검출 요약: 클래스별 (count, max_conf, 화면 내 평균 cx)
            summary = {}
            detections = []
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                    name = names.get(int(k), str(k))
                    cx = 0.5 * (x1 + x2)
                    s = summary.setdefault(name, {"n": 0, "max": 0.0, "cx_sum": 0.0})
                    s["n"] += 1
                    s["max"] = max(s["max"], float(c))
                    s["cx_sum"] += cx
                    det = {
                        "cls": int(k),
                        "name": name,
                        "conf": float(c),
                        "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    }
                    # 'traffic' 단일 클래스는 HSV 후처리로 red/green 라벨 부여
                    if name == "traffic":
                        tc = classify_bbox(frame, (x1, y1, x2, y2))
                        det["color"] = tc.color
                        det["red_ratio"] = tc.red_ratio
                        det["green_ratio"] = tc.green_ratio
                    detections.append(det)
            if detections:
                last_detections = detections
                last_detection_time = time.time()

            now = time.time()
            fps = n_frames / max(1e-6, now - t_start)
            display_detections = detections
            if not display_detections and args.persist_ms > 0:
                age_ms = (now - last_detection_time) * 1000
                if last_detections and age_ms <= args.persist_ms:
                    display_detections = last_detections
            if now - last_print > 0.3:   # 약 3Hz 콘솔 출력
                if summary:
                    parts = [
                        f"{n}×{v['n']}({v['max']:.2f}, cx={v['cx_sum']/v['n']:.0f})"
                        for n, v in summary.items()
                    ]
                    print(f"infer={infer_ms:5.1f}ms fps~{fps:4.1f}  " + " | ".join(parts))
                else:
                    print(f"infer={infer_ms:5.1f}ms fps~{fps:4.1f}  (no detection)")
                last_print = now

            web_state.set_status(
                detections=display_detections,
                infer_ms=float(infer_ms),
                fps=float(fps),
            )

            if args.show or args.save or args.web:
                vis = draw_detections(frame, display_detections)
                if args.web:
                    ok, buf = cv2.imencode(
                        ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                    )
                    if ok:
                        web_state.set_frame(buf.tobytes())
                if args.save:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.save, fourcc, 15.0, (w, h))
                        print(f"[save] writing -> {args.save}")
                    writer.write(vis)
                if args.show:
                    cv2.imshow("sign_yolo", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        cam.stop()
        web_state.update_control(0.0, 0.0)
        if rover_worker is not None:
            rover_worker.stop()
        if rover is not None:
            rover.close()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        if server is not None:
            server.shutdown()
            server.server_close()
        print("종료.")


if __name__ == "__main__":
    main()
