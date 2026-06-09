"""
Streaming KWS adapter — kws_stream 패키지의 StreamingKWSDetector 를
SignDetector 인터페이스 (polling detect() → (Sign, conf)) 로 래핑.

신규 streaming 모델 (kws_stream_deploy.pth) 을 기존 autodrive 의 SignDetector 자리에
드롭인 교체하기 위한 어댑터. autodrive 코드 변경 최소화.

설계:
  - 백그라운드 마이크 스레드: K66 → resample 16kHz → detector.process(chunk)
  - StreamingKWSDetector 의 on_event 콜백: 최신 이벤트 래치
  - detect() 폴링: 래치된 이벤트 1회 반환 후 클리어 (next call → NONE)
  - max_event_age_s 보다 오래된 이벤트는 폐기 (chatter 방지)
  - SignDetector 호환 dummy 속성 (last_sign_area_ratio 등)

사용:
  from perception.voice_detector_stream import VoiceDetectorStream
  det = VoiceDetectorStream("weights/kws_stream_deploy.pth", mic_device=0)
  sign, conf = det.detect()    # SignDetector 동일 시그니처
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from math import gcd
from typing import Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

from perception.sign_detector import Sign  # noqa: E402


class VoiceDetectorStream:
    """StreamingKWS 기반 detector with SignDetector-compatible polling.

    백그라운드 마이크 스레드가 audio chunk 를 StreamingKWSDetector 에
    지속 공급. 명령 검출 콜백 → 최신 이벤트 래치.
    detect() 는 래치를 1회 반환 후 클리어.
    """

    def __init__(self,
                 model_path: str,
                 mic_device=0,
                 max_event_age_s: float = 2.0,
                 device: str = "cpu",
                 threshold: Optional[float] = None,
                 energy_thresh: Optional[float] = None,
                 hop_s: float = 0.12,
                 debug: bool = False):
        # 무거운 import 는 실제 사용 시점에만
        from kws_stream.voice_detector import StreamingKWSDetector

        self.model_path = model_path
        self.mic_device = mic_device
        self.max_event_age_s = float(max_event_age_s)
        self.hop_s = float(hop_s)
        self._debug = debug

        # ---- 이벤트 래치 ----
        self._lock = threading.Lock()
        self._latched = None  # (sign_enum, conf, monotonic_time)

        def on_event(ev):
            """StreamingKWSDetector 콜백 — 이벤트 dict 받아 래치."""
            try:
                sign_str = ev.get("sign", "NONE")
                sign = getattr(Sign, sign_str, Sign.NONE)
                conf = float(ev.get("confidence", 0.0))
            except Exception:
                return
            with self._lock:
                self._latched = (sign, conf, time.monotonic())
            if self._debug:
                print(f"[voice_stream] {sign_str} conf={conf:.2f}")

        # ---- detector 생성 ----
        kwargs = {"device": device, "on_event": on_event}
        if threshold is not None:
            kwargs["threshold"] = float(threshold)
        if energy_thresh is not None:
            kwargs["energy_thresh"] = float(energy_thresh)
        if debug:
            kwargs["debug"] = True

        try:
            self._detector = StreamingKWSDetector(model_path, **kwargs)
            self._sr = int(self._detector.sr)
            self._stub = False
            print(f"[voice_stream] StreamingKWSDetector 로드: {model_path}  "
                  f"commands={self._detector.commands}  sr={self._sr}")
        except Exception as e:
            print(f"[voice_stream] 로드 실패 → stub 모드: {e}")
            self._detector = None
            self._sr = 16000
            self._stub = True

        # ---- SignDetector 호환 dummy 속성 ----
        self.last_sign_area_ratio: float = 0.0
        self.last_sign_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_npc_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_npc_area_ratio: float = 0.0
        self.last_detections: list = []

        # ---- 마이크 스레드 ----
        self._stop_evt = threading.Event()
        self._mic_thread: Optional[threading.Thread] = None
        if not self._stub:
            self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
            self._mic_thread.start()

    # ------------------------------------------------------------------
    # 마이크 루프 (K66 → 16kHz resample → detector.process)
    # ------------------------------------------------------------------
    def _mic_loop(self):
        try:
            import sounddevice as sd
            from scipy.signal import resample_poly
        except Exception as e:
            print(f"[voice_stream] sounddevice/scipy 임포트 실패: {e}")
            return

        # 디바이스 네이티브 sr 조회
        try:
            info = sd.query_devices(self.mic_device, "input")
            native_sr = int(info["default_samplerate"])
        except Exception:
            native_sr = self._sr

        resample_needed = (native_sr != self._sr)
        up = down = 1
        if resample_needed:
            g = gcd(self._sr, native_sr)
            up = self._sr // g
            down = native_sr // g
            print(f"[voice_stream] 마이크 네이티브 {native_sr}Hz → "
                  f"{self._sr}Hz 리샘플 (up={up}/down={down})")

        hop_native = int(self.hop_s * native_sr)
        q: queue.Queue = queue.Queue()

        def cb(indata, frames, t, status):
            if status and self._debug:
                print(f"[voice_stream] status: {status}", file=sys.stderr)
            chunk = indata[:, 0].astype("float32")
            if resample_needed:
                chunk = resample_poly(chunk, up, down).astype("float32")
            q.put(chunk)

        try:
            with sd.InputStream(samplerate=native_sr, channels=1,
                                blocksize=hop_native, dtype="float32",
                                device=self.mic_device, callback=cb):
                print(f"[voice_stream] 마이크 시작 (device={self.mic_device})")
                while not self._stop_evt.is_set():
                    try:
                        chunk = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    try:
                        self._detector.process(chunk)
                    except Exception as e:
                        if self._debug:
                            print(f"[voice_stream] process 에러: {e}")
        except Exception as e:
            print(f"[voice_stream] 마이크 스트림 에러: {e}")

    # ------------------------------------------------------------------
    # SignDetector 인터페이스
    # ------------------------------------------------------------------
    def detect(self, cam0_bgr=None, cam1_bgr=None) -> Tuple[Sign, float]:
        """폴링 — 래치된 이벤트 1회 반환 후 클리어. 오래된 건 폐기."""
        if self._stub:
            return Sign.NONE, 0.0
        with self._lock:
            ev = self._latched
            self._latched = None
        if ev is None:
            return Sign.NONE, 0.0
        sign, conf, when = ev
        if time.monotonic() - when > self.max_event_age_s:
            return Sign.NONE, 0.0
        return sign, conf

    def _raw_detect(self, bgr=None):
        return []

    @property
    def class_names(self):
        return None if self._stub else list(self._detector.commands)

    # ------------------------------------------------------------------
    def close(self):
        self._stop_evt.set()
        if self._mic_thread is not None:
            self._mic_thread.join(timeout=1.0)
            self._mic_thread = None
