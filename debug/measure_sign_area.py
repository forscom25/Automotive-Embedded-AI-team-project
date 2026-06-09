"""
바운딩박스 area_ratio 측정 도구 (trigger 임계값 튜닝용).

로버를 "여기서 ROUNDABOUT/STOP/etc trigger 시작" 하고 싶은 위치에 두고
실시간으로 각 표지판의 area_ratio (박스 면적 / 프레임 면적) 값을 확인.
거기서 측정된 값을 drive_state_machine.py 의 `min_area_ratio` 에 넣으면 됨.

화면 / 콘솔에 표시되는 것:
  - 각 박스에 "class conf area=0.0XXX" 라벨
  - 좌상단 패널: 클래스별 현재 최대 area_ratio + 최근 N초 max/min/avg
  - 콘솔: 1초마다 클래스별 현재 area_ratio 출력

사용:
  python3 project/debug/measure_sign_area.py
  브라우저: http://<jetson-ip>:8087/

옵션:
  --weights PATH    YOLO 가중치 (기본: weights/best.engine)
  --conf X          신뢰도 임계값 (기본 0.25 — 낮춰서 작은 박스도 잡힘)
  --imgsz N         추론 입력 크기 (기본 640, engine 빌드 값과 일치)
  --port P          웹 포트 (기본 8087)
  --window-s S      area_ratio 통계 window 길이 초 (기본 3.0)
  --log-hz X        콘솔 출력 빈도 Hz (기본 1.0)
"""

from __future__ import annotations

import argparse
import collections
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
sys.path.insert(0, ROVER_DIR)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from jetcam.csi_camera import CSICamera  # noqa: E402
from ultralytics import YOLO  # noqa: E402


CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2
CAPTURE_FPS = 30
JPEG_QUALITY = 70
DEFAULT_PORT = 8087


CLASS_COLORS = [
    (255, 80, 80), (80, 220, 120), (80, 160, 255),
    (230, 180, 60), (220, 90, 220), (80, 220, 220),
]


class Shared:
    def __init__(self, window_s):
        self.lock = threading.Lock()
        self.jpeg = None
        # 클래스별 area_ratio 시계열 (deque of (timestamp, area_ratio))
        self.history = collections.defaultdict(lambda: collections.deque())
        self.window_s = window_s
        # 클래스별 마지막 1프레임 모든 박스의 area_ratio list (큰 순)
        self.latest_per_class = {}
        self.infer_ms = 0.0
        self.fps = 0.0

    def set_jpeg(self, b):
        with self.lock:
            self.jpeg = b

    def get_jpeg(self):
        with self.lock:
            return self.jpeg

    def update_detections(self, per_class_areas, infer_ms, fps):
        """per_class_areas: {class_name: [area_ratio, ...]} 한 프레임 결과."""
        now = time.time()
        with self.lock:
            self.infer_ms = infer_ms
            self.fps = fps
            self.latest_per_class = {
                k: sorted(v, reverse=True) for k, v in per_class_areas.items()
            }
            # 시계열에 누적 (각 클래스의 max 박스만 기록)
            for cls, areas in per_class_areas.items():
                if not areas:
                    continue
                self.history[cls].append((now, max(areas)))
            # window 밖 제거
            cutoff = now - self.window_s
            for cls, dq in self.history.items():
                while dq and dq[0][0] < cutoff:
                    dq.popleft()

    def get_status(self):
        with self.lock:
            stats = {}
            for cls, dq in self.history.items():
                if not dq:
                    continue
                values = [v for _, v in dq]
                stats[cls] = {
                    "current": (self.latest_per_class.get(cls) or [0.0])[0],
                    "max": max(values),
                    "min": min(values),
                    "avg": sum(values) / len(values),
                    "n": len(values),
                }
            return {
                "infer_ms": self.infer_ms,
                "fps": self.fps,
                "window_s": self.window_s,
                "classes": stats,
                "latest_per_class": {
                    k: list(v) for k, v in self.latest_per_class.items()
                },
            }


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Sign Area Measure</title>
<style>
  body { margin:0; padding:10px; background:#0e1014; color:#e8eef2; font-family:monospace; }
  h2 { margin:0 0 8px; font-weight:normal; }
  .cam { max-width:960px; width:100%; border:1px solid #30363d; background:#000; }
  .panel { max-width:936px; margin-top:8px; padding:10px 12px;
           background:#182027; font-size:13px; line-height:1.55; }
  table { border-collapse:collapse; width:100%; }
  th, td { padding:4px 8px; text-align:right; border-bottom:1px solid #2d343a; }
  th:first-child, td:first-child { text-align:left; }
  .cur { color:#ffc800; font-weight:bold; }
  .muted { color:#9aa4ad; font-size:12px; }
</style></head>
<body>
<h2>Sign Area Measure
  <span class="muted">trigger 임계값 측정용 — 표지판 trigger 시작 위치에 로버 두고 "current" 값 읽기</span></h2>
<img class="cam" src="/stream" alt="cam">
<div class="panel">
  <div id="head" class="muted">connecting...</div>
  <table id="t">
    <thead>
      <tr><th>class</th><th>current</th><th>max</th><th>min</th><th>avg</th><th>N</th></tr>
    </thead>
    <tbody></tbody>
  </table>
</div>
<script>
function fmt(x) { return (x * 100).toFixed(3) + '%  (' + x.toFixed(4) + ')'; }
async function tick() {
  try {
    const r = await fetch('/status');
    const j = await r.json();
    document.getElementById('head').textContent =
      `infer=${j.infer_ms.toFixed(1)}ms  fps~${j.fps.toFixed(1)}  window=${j.window_s.toFixed(1)}s`;
    const rows = Object.entries(j.classes).sort((a, b) => b[1].current - a[1].current);
    const tbody = document.querySelector('#t tbody');
    tbody.innerHTML = rows.map(([cls, s]) =>
      `<tr><td>${cls}</td>` +
      `<td class="cur">${fmt(s.current)}</td>` +
      `<td>${fmt(s.max)}</td>` +
      `<td>${fmt(s.min)}</td>` +
      `<td>${fmt(s.avg)}</td>` +
      `<td>${s.n}</td></tr>`).join('');
  } catch (e) {
    document.getElementById('head').textContent = 'disconnected';
  }
}
setInterval(tick, 200);
tick();
</script>
</body></html>
""".encode("utf-8")


class CameraWorker(threading.Thread):
    def __init__(self, device_id):
        super().__init__(daemon=True)
        self.device_id = device_id
        self._stop = False
        self._lock = threading.Lock()
        self._bgr = None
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
                self._bgr = bgr

    def latest(self):
        with self._lock:
            return self._bgr

    def stop(self):
        self._stop = True


def draw_overlay(bgr, detections, names, infer_ms, fps):
    vis = bgr.copy()
    h, w = vis.shape[:2]
    frame_area = float(max(1, h * w))
    # 같은 클래스끼리 색 일관성 위해 cls_id 기반 컬러
    for x1, y1, x2, y2, conf, k in detections:
        x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
        area_ratio = (x2 - x1) * (y2 - y1) / frame_area
        name = names.get(int(k), str(k))
        color = CLASS_COLORS[int(k) % len(CLASS_COLORS)]
        label = f"{name} {conf:.2f} area={area_ratio:.4f}"
        cv2.rectangle(vis, (x1i, y1i), (x2i, y2i), color, 2)
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly1 = max(0, y1i - th - bl - 4)
        ly2 = max(th + bl + 4, y1i)
        cv2.rectangle(vis, (x1i, ly1), (x1i + tw + 6, ly2), color, -1)
        cv2.putText(vis, label, (x1i + 3, ly2 - bl - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    # 상단 헤더
    cv2.rectangle(vis, (0, 0), (w, 24), (0, 0, 0), -1)
    cv2.putText(vis, f"infer={infer_ms:5.1f}ms  fps~{fps:4.1f}  N={len(detections)}",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 1, cv2.LINE_AA)
    return vis


def make_handler(shared):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", INDEX_HTML)
            elif self.path == "/status":
                body = json.dumps(shared.get_status()).encode()
                self._send(200, "application/json", body)
            elif self.path == "/stream":
                self._stream()
            else:
                self.send_error(404)

        def _send(self, status, ctype, body):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            boundary = "frame"
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header(
                "Content-Type", f"multipart/x-mixed-replace; boundary={boundary}"
            )
            self.end_headers()
            try:
                last = None
                while True:
                    jpg = shared.get_jpeg()
                    if jpg is not None and jpg is not last:
                        self.wfile.write(
                            b"--" + boundary.encode() + b"\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(jpg)).encode()
                            + b"\r\n\r\n" + jpg + b"\r\n"
                        )
                        last = jpg
                    else:
                        time.sleep(0.01)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights",
                    default=os.path.join(PROJECT_DIR, "weights", "best.engine"))
    ap.add_argument("--conf", type=float, default=0.25,
                    help="낮춰서 작은/멀리 있는 박스도 잡힘 (튜닝 목적)")
    ap.add_argument("--iou", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--window-s", type=float, default=3.0,
                    help="area_ratio max/min/avg 통계 window 초")
    ap.add_argument("--log-hz", type=float, default=1.0,
                    help="콘솔 출력 빈도 Hz")
    ap.add_argument("--cam", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.weights):
        print(f"[error] 가중치 없음: {args.weights}")
        return

    print(f"[load] {args.weights}")
    model = YOLO(args.weights)
    names = model.names
    print(f"[load] classes: {names}")

    # warmup
    try:
        _ = model.predict(
            np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8),
            imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False,
        )
    except Exception as e:
        print(f"[warn] warmup 실패: {e}")

    cam = CameraWorker(args.cam)
    cam.start()
    for _ in range(80):
        if cam.latest() is not None or cam.dead:
            break
        time.sleep(0.1)
    if cam.dead:
        return

    shared = Shared(args.window_s)
    stop_evt = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(shared))
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    print()
    print(f"브라우저: http://<jetson-ip>:{args.port}/")
    print("종료: Ctrl+C")
    print()

    n_frames = 0
    t_start = time.time()
    last_log_t = 0.0
    log_period = 1.0 / max(0.1, args.log_hz)

    try:
        while not stop_evt.is_set():
            bgr = cam.latest()
            if bgr is None:
                time.sleep(0.01)
                continue
            h, w = bgr.shape[:2]
            frame_area = float(max(1, h * w))

            t0 = time.perf_counter()
            results = model.predict(
                bgr, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                verbose=False,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0
            n_frames += 1
            fps = n_frames / max(1e-6, time.time() - t_start)

            r = results[0]
            boxes = r.boxes
            detections = []
            per_class_areas = collections.defaultdict(list)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                    detections.append((x1, y1, x2, y2, float(c), int(k)))
                    area_ratio = (x2 - x1) * (y2 - y1) / frame_area
                    per_class_areas[names.get(int(k), str(k))].append(float(area_ratio))

            shared.update_detections(per_class_areas, infer_ms, fps)

            now = time.time()
            if now - last_log_t > log_period:
                if per_class_areas:
                    parts = [
                        f"{cls}: max={max(v):.4f} n={len(v)}"
                        for cls, v in per_class_areas.items()
                    ]
                    print(f"[area] " + " | ".join(parts))
                last_log_t = now

            vis = draw_overlay(bgr, detections, names, infer_ms, fps)
            ok, buf = cv2.imencode(
                ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
            )
            if ok:
                shared.set_jpeg(buf.tobytes())
    finally:
        cam.stop()
        server.shutdown()
        server.server_close()
        print("종료.")


if __name__ == "__main__":
    main()
