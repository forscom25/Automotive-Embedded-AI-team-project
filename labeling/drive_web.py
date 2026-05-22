"""
브라우저로 rover 조작 + 영상 녹화

Windows 등 클라이언트 브라우저에서  http://<jetson-ip>:8080/  접속:
  - cam0 라이브 영상
  - WASD 키 hold 인식 → 조향/속도 누적·감쇠 (SSH stdin 의 hold 미인식 한계 해결)
  - 녹화 토글 버튼으로 mp4 저장 (project/dataset/videos/drive_*.mp4)
  - 0.5초 이상 통신 단절 시 자동 정지

실행:
  $ python3 project/drive_web.py
  종료: Ctrl+C
"""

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
sys.path.insert(0, ROVER_DIR)  # jetcam 임포트용

import cv2
import serial
from jetcam.csi_camera import CSICamera


# ---- 캡처 ----
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DOWNSAMPLE = 2
CAPTURE_FPS = 30
OUT_FPS = 30
OUT_W = CAPTURE_WIDTH // DOWNSAMPLE
OUT_H = CAPTURE_HEIGHT // DOWNSAMPLE
JPEG_QUALITY = 70
PORT = 8080

# ---- rover ----
ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200

# ---- 운전 파라미터 ----
# 카메라가 후방에 설치돼 있으면 True. 시각 기준 W = 화면 위로 가속이지만
# rover 는 후진해야 시각적으로 "앞으로" 가는 효과. steer 도 좌우 반전.
INVERT_CONTROLS = True

MAX_STEER = 1.0
MAX_SPEED = 0.2           # JS 가 보내는 speed 의 한계 (W/S 가속 한계)
# 코너링 강도 (W+A / W+D 모드). 0 < CORNER_GAIN < 1.0 이면 양쪽 휠 같은 방향, 안쪽만 느림.
#   0.4~0.6 = 자연스러운 코너 (안쪽 휠도 회전 유지)
#   1.0     = 안쪽 휠 정지
#   >1.0    = 안쪽 휠 역회전 (제자리 선회 비슷, 자연스럽지 않음)
CORNER_GAIN = 1.0
# A/D 단독 (정지 중 회전) — pivot 모드. 양쪽 휠 반대 방향, |출력| ≤ WHEEL_MAX
PIVOT_SPEED = 0.35
PIVOT_DEADZONE = 0.05     # |speed| 이 이 이하면 pivot 모드 (정지 간주)
WHEEL_MAX = 0.35          # 휠 출력 절대 한계 (stall friction 임계 위 권장)
# 하드웨어 비대칭(휠 마운트 헐거움/타이어 마모) 으로 인한 직진 편향 보정.
# rover 액추에이터 프레임 (INVERT 적용 이후). 0.0 = 보정 없음.
# 직진할 때 끌리는 반대 방향으로 ±0.02 단위로 시작해 미세조정.
# 부호 양수/음수는 INVERT 와 합쳐서 실측으로 결정.
STEER_TRIM = -0.08

# ---- 안전 ----
CONTROL_TIMEOUT_S = 0.5   # 이 시간 동안 /control 없으면 0 으로
SEND_PERIOD_S = 0.02      # 50Hz 로 rover 송신 (반응성)


class RoverSerial:
    def __init__(self, port, baud):
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
            self.ok = True
            print(f"[rover] 연결: {port}")
        except Exception as e:
            print(f"[rover] 연결 실패 ({port}): {e}")
            print("[rover] 모터 제어 비활성. 영상 녹화/스트리밍만 진행합니다.")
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
    """drive_road_following_dual_web.py 와 동일한 두 모드 식.

    |speed| ≈ 0  → pivot (A/D 단독). 양쪽 휠 반대 방향. trim 미적용 (idle 회전 방지).
    |speed| > 0  → 차동 구동 (W+A / W+D). 양쪽 휠 같은 방향, 안쪽만 느림. trim 적용.

    차동 구동:
      L = -v * (1 - (s+TRIM) * CORNER_GAIN)
      R = -v * (1 + (s+TRIM) * CORNER_GAIN)
    CORNER_GAIN < 1.0 이면 안쪽 휠도 같은 방향으로 회전 유지 → 자연스러운 코너.
    """
    v = clip(speed, MAX_SPEED)
    if abs(v) < PIVOT_DEADZONE:
        # 제자리 선회. trim 은 정지 중 idle 자체 회전 만들지 않도록 빼고 적용.
        s = clip(steer, MAX_STEER)
        L = clip(-s * PIVOT_SPEED, WHEEL_MAX)
        R = clip(+s * PIVOT_SPEED, WHEEL_MAX)
    else:
        s = clip(steer + STEER_TRIM, MAX_STEER)
        L = clip(-v * (1.0 - s * CORNER_GAIN), WHEEL_MAX)
        R = clip(-v * (1.0 + s * CORNER_GAIN), WHEEL_MAX)
    return L, R


class State:
    """양쪽 카메라(cam0, cam1) 의 latest JPEG / video writer / 녹화 상태를 함께 관리."""

    def __init__(self):
        # 락 분리: control 은 카메라/녹화 락과 경합하면 안 됨 (반응성)
        self.ctrl_lock = threading.Lock()
        self.cam_lock = threading.Lock()
        # 운전 제어
        self.target_steer = 0.0
        self.target_speed = 0.0
        self.last_control_time = 0.0
        # 카메라/녹화 (device_id 0, 1 별)
        self.latest_jpeg = {0: None, 1: None}
        self.video_writer = {0: None, 1: None}
        self.video_path = {0: None, 1: None}
        self.frames_written = {0: 0, 1: 0}
        self.recording = False

    def update_control(self, steer, speed):
        if INVERT_CONTROLS:
            steer = -steer
            speed = -speed
        with self.ctrl_lock:
            self.target_steer = clip(steer, MAX_STEER)
            self.target_speed = clip(speed, MAX_SPEED)
            self.last_control_time = time.time()

    def get_control(self):
        with self.ctrl_lock:
            t = self.last_control_time
            s = self.target_steer
            v = self.target_speed
        if time.time() - t > CONTROL_TIMEOUT_S:
            return 0.0, 0.0
        return s, v

    def start_recording(self):
        """양쪽 카메라 동시 녹화 시작. record_cam0_<ts>.mp4 + record_cam1_<ts>.mp4 페어."""
        with self.cam_lock:
            if self.recording:
                return dict(self.video_path)
            os.makedirs(VIDEO_DIR, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            paths = {}
            writers = {}
            for dev in (0, 1):
                p = os.path.join(VIDEO_DIR, f"record_cam{dev}_{ts}.mp4")
                w = cv2.VideoWriter(p, fourcc, OUT_FPS, (OUT_W, OUT_H))
                if not w.isOpened():
                    print(f"[record] VideoWriter 열기 실패: {p}")
                    # 이미 연 것 정리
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
        # 락 내부에서 상태만 swap, writer.release() 는 락 밖에서 실행
        # (release 도중 카메라 스레드가 해제된 writer 에 write -> segfault 방지)
        with self.cam_lock:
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
        # 락 풀린 뒤 release. 이 시점에 카메라 스레드는 recording=False 를 보고 skip
        for w in writers_to_release:
            try:
                w.release()
            except Exception:
                pass
        for dev in (0, 1):
            print(f"[record] 종료 cam{dev}: {paths[dev]} ({counts[dev]} frames)")
        return paths, counts

    def write_frame(self, dev_id, bgr):
        # 쓰기와 stop_recording 의 release 사이 race 방지를 위해 락 안에서 전부 수행.
        # cv2.VideoWriter.write 는 보통 수 ms. control 락과 분리되어 있어 운전에 영향 없음.
        with self.cam_lock:
            if not self.recording or self.video_writer[dev_id] is None:
                return
            self.video_writer[dev_id].write(bgr)
            self.frames_written[dev_id] += 1

    def set_jpeg(self, dev_id, b):
        with self.cam_lock:
            self.latest_jpeg[dev_id] = b

    def get_jpeg(self, dev_id):
        with self.cam_lock:
            return self.latest_jpeg[dev_id]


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
                self.state.write_frame(dev, bgr)
                ok, buf = cv2.imencode(
                    ".jpg", bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                )
                if ok:
                    self.state.set_jpeg(dev, buf.tobytes())
                fails = 0
            except Exception as e:
                fails += 1
                if fails == 1 or fails % 30 == 0:
                    print(f"[cam{dev}] read 실패 #{fails}: {e}")
                time.sleep(0.01)

    def stop(self):
        self._stop = True


class RoverWorker(threading.Thread):
    """일정 주기로 rover 에 wheel 명령 송신 (safety 포함)."""

    def __init__(self, state, rover):
        super().__init__(daemon=True)
        self.state = state
        self.rover = rover
        self._stop = False

    def run(self):
        while not self._stop:
            steer, speed = self.state.get_control()
            L, R = compute_LR(steer, speed)
            self.rover.set_wheels(L, R)
            time.sleep(SEND_PERIOD_S)

    def stop(self):
        self._stop = True


INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Drive Web Controller</title>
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
  .keys { display: grid; grid-template-columns: repeat(3, 56px); gap: 4px; margin-top: 10px; }
  .key { padding: 14px 0; text-align: center; background: #1c1c1c; border-radius: 6px; user-select: none; font-size: 13px; }
  .key.active { background: #1f6feb; color: white; }
  .help { font-size: 12px; color: #888; margin-top: 12px; }
</style></head>
<body>
<h2>Drive Web Controller <span style="color:#888;font-size:13px">(키 입력하려면 페이지를 한 번 클릭)</span></h2>
<div class="cams">
  <div class="camcol"><div class="camlabel">cam1 (left)</div><img class="cam" src="/stream1" alt="cam1" /></div>
  <div class="camcol"><div class="camlabel">cam0 (right)</div><img class="cam" src="/stream0" alt="cam0" /></div>
</div>
<div id="status">connecting...</div>
<div>
  <button id="recbtn" onclick="toggleRecord()">● Start Record</button>
  <button onclick="emergencyStop()">■ Emergency Stop</button>
</div>
<div class="keys">
  <div></div><div class="key" id="key-w">W</div><div></div>
  <div class="key" id="key-a">A</div><div class="key" id="key-s">S</div><div class="key" id="key-d">D</div>
  <div></div><div class="key" id="key- ">SPACE</div><div></div>
</div>
<p class="help">
  W/S 또는 ↑/↓ = 전/후진,  A/D 또는 ←/→ = 좌/우 조향,  SPACE = 즉시 정지<br>
  물리 키 위치 기준으로 입력받기 때문에 <b>한/영 한국어 모드여도 동작</b>합니다.<br>
  누르면 즉시 최대값, 떼면 즉시 0. 0.5초 통신 끊기면 서버가 자동 정지.
</p>

<script>
const keys = new Set();
let steer = 0, speed = 0;
let recording = false;

// 반응성 우선: 키 누르면 즉시 max, 떼면 즉시 0 (ramp/decay 없음)
const MAX_SPEED = 0.2;
const MAX_STEER = 0.8;   // 1.0 = inside wheel 정지 (너무 tight). 0.8 이면 안쪽 바퀴 20% 살아있어 자연스러운 turn

function updateKeyVis() {
  ['w','a','s','d',' '].forEach(k => {
    const el = document.getElementById('key-' + k);
    if (el) el.classList.toggle('active', keys.has(k));
  });
}

// 물리 키 위치(e.code) 기준 매핑.
// e.key 는 IME(한/영) 나 키보드 레이아웃에 영향 받아 'w' 대신 'ㅈ' 같은 값이 올 수 있음.
// e.code 는 항상 같은 위치 = 'KeyW' 로 들어와서 IME 와 무관하게 동작.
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

function recomputeTargets() {
  if (keys.has(' ')) { steer = 0; speed = 0; return; }
  // 전후진: 동시 누름이면 0
  if (keys.has('w') && !keys.has('s'))      speed = MAX_SPEED;
  else if (keys.has('s') && !keys.has('w')) speed = -MAX_SPEED;
  else                                       speed = 0;
  // 조향: 동시 누름이면 0
  if (keys.has('a') && !keys.has('d'))      steer = -MAX_STEER;
  else if (keys.has('d') && !keys.has('a')) steer = MAX_STEER;
  else                                       steer = 0;
}

// 동시에 진행 중인 /control 요청은 최대 1개. 새 요청 들어오면 이전 요청 abort.
// keepalive 제거 — keepalive 큐는 별도 처리 경로라 큐가 쌓이면 3초+ 지연 가능.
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

function refreshStatus() {
  const recTxt = recording ? '🔴 REC  ' : '';
  document.getElementById('status').textContent =
    `${recTxt}steer=${steer.toFixed(2)}  speed=${speed.toFixed(2)}  keys=[${[...keys].join(',')}]`;
}

document.addEventListener('keydown', e => {
  const k = normalizeKey(e);
  if (k !== null) {
    e.preventDefault();
    if (!keys.has(k)) {              // OS 의 키 repeat 무시 (이미 눌린 상태면 skip)
      keys.add(k);
      recomputeTargets();
      sendControl();                  // 키 눌리는 즉시 전송 → 서버 latency = network RTT 만
      updateKeyVis();
      refreshStatus();
    }
  }
});
document.addEventListener('keyup', e => {
  const k = normalizeKey(e);
  if (k !== null) {
    keys.delete(k);
    recomputeTargets();
    sendControl();                    // 떼는 즉시 정지 명령 전송
    updateKeyVis();
    refreshStatus();
  }
});

// 페이지 포커스 잃을 때 키 stuck 방지 (버튼 클릭 / 알트탭 등)
window.addEventListener('blur', () => {
  keys.clear();
  recomputeTargets();
  sendControl();
  updateKeyVis();
  refreshStatus();
});

// Heartbeat: 서버의 CONTROL_TIMEOUT_S (0.5s) 안전장치 유지 + 상태 표시.
// 키 이벤트에서 이미 즉시 보내므로 이 주기는 빠를 필요 없음.
setInterval(() => {
  sendControl();
  refreshStatus();
}, 100);

async function toggleRecord() {
  const ep = recording ? '/stop_record' : '/start_record';
  try {
    const r = await fetch(ep, {method: 'POST'});
    const j = await r.json();
    recording = !!j.recording;
  } catch (e) {
    console.error(e);
  }
  const b = document.getElementById('recbtn');
  b.textContent = recording ? '■ Stop Record' : '● Start Record';
  b.classList.toggle('rec-on', recording);
}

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
        for dev in (0, 1):
            if self.path == f"/stream{dev}":
                self._stream(dev)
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
                jpeg = state.get_jpeg(dev)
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
    print("== Drive Web Controller ==")
    print("카메라 워커 시작 (cam0, cam1) ...")
    cam_workers = [CameraWorker(state, 0), CameraWorker(state, 1)]
    for w in cam_workers:
        w.start()

    # 양쪽 첫 프레임 잡힐 때까지 잠시 대기 (또는 dead 판정)
    for _ in range(80):
        ready = all(state.get_jpeg(w.device_id) is not None or w.dead
                    for w in cam_workers)
        if ready:
            break
        time.sleep(0.1)

    if all(w.dead for w in cam_workers):
        print("양쪽 카메라 모두 사용 불가. 케이블/슬롯/nvargus-daemon 확인.")
        return
    for w in cam_workers:
        if w.dead:
            print(f"[cam{w.device_id}] dead — 한쪽만 진행합니다.")

    print("rover serial 연결 시도 ...")
    rover = RoverSerial(ROVER_PORT, ROVER_BAUD)
    rover_worker = RoverWorker(state, rover)
    rover_worker.start()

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
        state.stop_recording()
        rover.close()
        server.server_close()


if __name__ == "__main__":
    main()
