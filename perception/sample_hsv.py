"""
이미지에서 직접 HSV 값 추출 → 추천 범위 출력 (헤드리스 OK).

4가지 모드:
  1) YOLO 자동 (기본): best.pt 로 traffic 박스 찾고 각 박스 HSV 분석
     $ python3 project/sample_hsv.py <image>

  2) 수동 박스: 좌표 직접 지정
     $ python3 project/sample_hsv.py <image> --bbox X1,Y1,X2,Y2

  3) 웹 (헤드리스에서도 마우스로 박스 그리기) — 추천:
     $ python3 project/sample_hsv.py <image> --web
     브라우저: http://<jetson-ip>:8085/

  4) GUI (디스플레이 필요): 클릭/드래그
     $ python3 project/sample_hsv.py <image> --gui

옵션:
  --weights  YOLO 가중치 (기본 project/weights/best.engine, 없으면 --weights .../best.pt 명시)
  --conf     YOLO 신뢰도 임계값 (기본 0.25)
  --pad      박스 안쪽으로 줄이기 (기본 0). LED 만 보고 싶을 때 사용.
             예: --pad 4 -> 박스 사방 4px 줄여서 테두리 배경 제외.
  --port     --web 포트 (기본 8085)
"""

import argparse
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import cv2
import numpy as np


def stat_line(arr):
    return (int(arr.min()),
            int(np.percentile(arr, 5)),
            int(np.median(arr)),
            int(np.percentile(arr, 95)),
            int(arr.max()))


def stats_text(hsv_px):
    h, s, v = hsv_px[:, 0], hsv_px[:, 1], hsv_px[:, 2]
    return (f"N = {len(hsv_px)} px\n"
            f"H  min/p5/med/p95/max = {stat_line(h)}\n"
            f"S  min/p5/med/p95/max = {stat_line(s)}\n"
            f"V  min/p5/med/p95/max = {stat_line(v)}")


def suggest_text(hsv_px):
    """추천 HSV 범위 문자열. wrap-around 감지 시 두 밴드, 아니면 단일 밴드.
    카메라가 빨강을 다른 H 영역으로 잡는 경우가 있으므로 단일 밴드 케이스에선
    RED_RANGES / GREEN_RANGE 양쪽 형식을 모두 출력해서 사용자가 선택."""
    h = hsv_px[:, 0]
    s = hsv_px[:, 1]
    v = hsv_px[:, 2]
    s_min = max(0, int(np.percentile(s, 5)) - 15)
    v_min = max(0, int(np.percentile(v, 5)) - 15)

    low_h = h[h <= 30]
    high_h = h[h >= 150]
    n = max(1, len(h))

    lines = []
    if len(low_h) > 0.2 * n and len(high_h) > 0.2 * n:
        # 빨강 wrap-around (전형적)
        rh1 = min(int(np.percentile(low_h, 95)) + 3, 30)
        rh2 = max(int(np.percentile(high_h, 5)) - 3, 130)
        lines.append("# H wrap-around 감지 — 전형적인 빨강. RED_RANGES 에 복붙:")
        lines.append("RED_RANGES = (")
        lines.append(f"    ((0, {s_min}, {v_min}), ({rh1}, 255, 255)),")
        lines.append(f"    (({rh2}, {s_min}, {v_min}), (179, 255, 255)),")
        lines.append(")")
    else:
        # 단일 H 영역 — RED 와 GREEN 형식 모두 출력
        h_lo = max(0, int(np.percentile(h, 5)) - 3)
        h_hi = min(179, int(np.percentile(h, 95)) + 3)
        lines.append(f"# H 단일 영역 ≈ {h_lo}~{h_hi}")
        lines.append("")
        lines.append("# 빨강용 (카메라가 빨강을 이 H 영역으로 잡을 때) — RED_RANGES 에:")
        lines.append("RED_RANGES = (")
        lines.append(f"    (({h_lo}, {s_min}, {v_min}), ({h_hi}, 255, 255)),")
        lines.append(")")
        lines.append("")
        lines.append("# 초록용 — GREEN_RANGE 에:")
        lines.append(f"GREEN_RANGE = (({h_lo}, {s_min}, {v_min}), "
                     f"({h_hi}, 255, 255))")
    return "\n".join(lines)


def crop_hsv(hsv, x1, y1, x2, y2, pad):
    h, w = hsv.shape[:2]
    x1 = max(0, x1 + pad)
    y1 = max(0, y1 + pad)
    x2 = min(w, x2 - pad)
    y2 = min(h, y2 - pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return hsv[y1:y2, x1:x2].reshape(-1, 3)


def analyze(hsv, x1, y1, x2, y2, pad, label):
    print(f"\n=== {label}: ({x1},{y1})-({x2},{y2}) pad={pad} ===")
    px = crop_hsv(hsv, x1, y1, x2, y2, pad)
    if px is None:
        print("[skip] 박스가 너무 작음")
        return
    print(stats_text(px))
    print()
    print(suggest_text(px))


def yolo_mode(bgr, hsv, weights, conf, pad):
    if not os.path.exists(weights):
        print(f"[error] 가중치 없음: {weights}")
        return
    from ultralytics import YOLO
    print(f"[load] {weights}")
    model = YOLO(weights)
    names = model.names
    print(f"[load] classes: {names}")
    results = model.predict(bgr, conf=conf, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        print("[yolo] 검출 없음. --conf 낮추거나 --bbox 로 수동 지정.")
        return
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    for i, ((x1, y1, x2, y2), c, k) in enumerate(zip(xyxy, confs, clss)):
        name = names.get(int(k), str(k))
        label = f"yolo box #{i} {name} conf={c:.2f}"
        analyze(hsv, int(x1), int(y1), int(x2), int(y2), pad, label)


def gui_mode(bgr, hsv, pad):
    WIN = "hsv_inspector"
    state = {"dragging": False, "x1": None, "y1": None, "x2": None, "y2": None,
             "samples": []}

    def on_mouse(event, x, y, flags, _):
        h_, w_ = hsv.shape[:2]
        x = max(0, min(w_ - 1, x))
        y = max(0, min(h_ - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["x1"], state["y1"] = x, y
            state["x2"], state["y2"] = x, y
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["x2"], state["y2"] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False
            state["x2"], state["y2"] = x, y
            xa, xb = sorted((state["x1"], state["x2"]))
            ya, yb = sorted((state["y1"], state["y2"]))
            if xb - xa < 2 or yb - ya < 2:
                pix = hsv[ya, xa]
                print(f"[click] ({xa},{ya}) HSV="
                      f"({int(pix[0])},{int(pix[1])},{int(pix[2])})")
                return
            px = crop_hsv(hsv, xa, ya, xb, yb, pad)
            if px is None:
                return
            state["samples"].append(px)
            all_px = np.vstack(state["samples"])
            print(f"\n[box] ({xa},{ya})-({xb},{yb})  누적={len(all_px)} px")
            print(stats_text(all_px))
            print()
            print(suggest_text(all_px))

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)
    print("좌클릭=픽셀HSV, 드래그=박스HSV+추천, c=초기화, q=종료")

    while True:
        vis = bgr.copy()
        if state["x1"] is not None:
            cv2.rectangle(vis, (state["x1"], state["y1"]),
                          (state["x2"], state["y2"]), (0, 255, 255), 1)
        cv2.imshow(WIN, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            state["samples"] = []
            print("[누적] 초기화")
    cv2.destroyAllWindows()


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>HSV Sampler</title>
<style>
  body { background:#101214; color:#e8eef2; font-family:monospace; margin:10px; }
  h3 { margin: 0 0 6px; font-weight: normal; }
  .hint { color:#9aa4ad; font-size:12px; margin-bottom:8px; }
  .wrap { display:flex; gap:12px; align-items:flex-start; flex-wrap:wrap; }
  canvas { display:block; border:1px solid #30363d; cursor:crosshair;
           max-width: 100%; background:#000; }
  #out { background:#182027; padding:10px 12px; min-width:420px;
         white-space:pre-wrap; font-size:13px; line-height:1.5;
         border:1px solid #30363d; }
  button { background:#1f6feb; color:#fff; border:0; padding:8px 14px;
           border-radius:6px; cursor:pointer; margin:4px 4px 8px 0;
           font-family:monospace; }
  button.clear { background:#666; }
</style></head>
<body>
<h3>HSV Sampler — 박스 드래그해서 HSV 범위 추출</h3>
<p class="hint">
  좌클릭 드래그 = 박스 그리기 (자동 누적).
  여러 박스 그리면 누적된 모든 픽셀 기준으로 추천 범위 계산.
  Reset 으로 누적 초기화.
</p>
<div class="wrap">
  <canvas id="c"></canvas>
  <div>
    <button class="clear" onclick="resetSamples()">Reset 누적</button>
    <pre id="out">박스를 그려보세요.</pre>
  </div>
</div>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
const out = document.getElementById('out');
const img = new Image();
img.onload = () => {
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  redraw();
};
img.src = '/image';

let dragging = false;
let dx1=0, dy1=0, dx2=0, dy2=0;
let boxes = [];   // committed boxes

function pos(e) {
  const r = c.getBoundingClientRect();
  const sx = c.width / r.width;
  const sy = c.height / r.height;
  return {
    x: Math.max(0, Math.min(c.width - 1, Math.round((e.clientX - r.left) * sx))),
    y: Math.max(0, Math.min(c.height - 1, Math.round((e.clientY - r.top) * sy))),
  };
}

function redraw() {
  ctx.drawImage(img, 0, 0);
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#0f0';
  boxes.forEach(b => ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1));
  if (dragging) {
    ctx.strokeStyle = '#ff0';
    ctx.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
  }
}

c.addEventListener('mousedown', e => {
  const p = pos(e);
  dx1 = dx2 = p.x; dy1 = dy2 = p.y;
  dragging = true;
  redraw();
});
c.addEventListener('mousemove', e => {
  if (!dragging) return;
  const p = pos(e);
  dx2 = p.x; dy2 = p.y;
  redraw();
});
c.addEventListener('mouseup', async e => {
  if (!dragging) return;
  dragging = false;
  const xa = Math.min(dx1, dx2), xb = Math.max(dx1, dx2);
  const ya = Math.min(dy1, dy2), yb = Math.max(dy1, dy2);
  if (xb - xa < 2 || yb - ya < 2) { redraw(); return; }
  boxes.push({x1: xa, y1: ya, x2: xb, y2: yb});
  redraw();
  const res = await fetch('/sample', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({boxes}),
  });
  const j = await res.json();
  out.textContent = j.text || '(no result)';
});

async function resetSamples() {
  boxes = [];
  redraw();
  out.textContent = '초기화됨. 새 박스를 그리세요.';
}
</script>
</body></html>
""".encode("utf-8")


def web_mode(bgr, hsv, port):
    ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        print("[error] 이미지 인코딩 실패")
        return
    img_bytes = jpg.tobytes()

    def handle_sample(boxes):
        pixels = []
        for b in boxes:
            x1 = int(b.get("x1", 0))
            y1 = int(b.get("y1", 0))
            x2 = int(b.get("x2", 0))
            y2 = int(b.get("y2", 0))
            px = crop_hsv(hsv, x1, y1, x2, y2, pad=0)
            if px is not None:
                pixels.append(px)
        if not pixels:
            return "유효 박스 없음."
        all_px = np.vstack(pixels)
        parts = [f"누적 박스: {len(pixels)}개", stats_text(all_px), "",
                 suggest_text(all_px)]
        return "\n".join(parts)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", INDEX_HTML)
            elif self.path == "/image":
                self._send(200, "image/jpeg", img_bytes)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/sample":
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    data = json.loads(self.rfile.read(length).decode())
                    text = handle_sample(data.get("boxes", []))
                except Exception as e:
                    text = f"[error] {e}"
                body = json.dumps({"text": text}).encode()
                self._send(200, "application/json", body)
            else:
                self.send_error(404)

        def _send(self, status, ctype, body):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"\n브라우저: http://<jetson-ip>:{port}/")
    print("종료: Ctrl+C\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료.")
    finally:
        server.server_close()


def parse_bbox(s):
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox 는 X1,Y1,X2,Y2 형식")
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="이미지 경로")
    ap.add_argument("--bbox", default=None,
                    help="수동 박스: X1,Y1,X2,Y2")
    ap.add_argument("--web", action="store_true",
                    help="브라우저에서 박스 드래그 (헤드리스 OK)")
    ap.add_argument("--gui", action="store_true",
                    help="cv2 GUI (디스플레이 필요)")
    ap.add_argument("--port", type=int, default=8085,
                    help="--web 포트 (기본 8085)")
    ap.add_argument("--weights",
                    default=os.path.join(PROJECT_DIR, "weights", "best.engine"),
                    help="YOLO 가중치 경로 (기본: project/weights/best.engine)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="YOLO 신뢰도 임계값 (기본 0.25)")
    ap.add_argument("--pad", type=int, default=0,
                    help="박스 안쪽으로 줄이기 (기본 0)")
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        print(f"이미지 로드 실패: {args.image}")
        return
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    print(f"loaded {args.image}  shape={bgr.shape}")

    if args.web:
        web_mode(bgr, hsv, args.port)
        return
    if args.gui:
        gui_mode(bgr, hsv, args.pad)
        return
    if args.bbox:
        x1, y1, x2, y2 = parse_bbox(args.bbox)
        analyze(hsv, x1, y1, x2, y2, args.pad, "manual bbox")
        return
    yolo_mode(bgr, hsv, args.weights, args.conf, args.pad)


if __name__ == "__main__":
    main()
