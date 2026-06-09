"""
음성 명령 인지 모듈 (KWS) — SignDetector 의 drop-in 대체.

마이크 음성 키워드 → (Sign, conf) 산출. 기존 YOLO 표지 검출(sign_detector)을
파이프라인에서 빼고, 같은 Sign 채널로 행동 명령을 주입한다. FSM/State/제어
루프는 0줄 수정. autodrive 에서 다음 두 줄만 교체:

    # from perception.sign_detector import Sign, SignDetector
    from perception.sign_detector import Sign            # enum 은 그대로 사용
    from perception.voice_detector import VoiceDetector

    # sign_detector = SignDetector(weights=YOLO_WEIGHTS)
    sign_detector = VoiceDetector("weights/kws_model.pt", mic_device=0)

SignDetector 와 호환되는 인터페이스:
    detect(cam0_bgr=None, cam1_bgr=None) -> (Sign, float)   # 카메라 인자 무시
    last_sign_area_ratio / last_sign_bbox                   # 0.0 / None (음성엔 없음)
    last_npc_area_ratio  / last_npc_bbox                    # 0.0 / None
    last_detections                                         # [] (오버레이 안전)
    _raw_detect(bgr=None) -> []                             # with_manual viz 호환

────────────────────────────────────────────────────────────────────
동작 구조 (핵심):
  - 마이크는 백그라운드 스레드가 끊김 없이 스트리밍 → ring buffer.
  - 별도 KWS 스레드가 hop 마다 최근 DURATION_S 윈도우를 추론.
  - detect() 는 추론을 하지 않고, latch 된 마지막 결과만 즉시 반환 (non-blocking).

  한 번 외친 명령 → FSM 한 번 전이 보장:
    [입구] VAD(에너지) + conf 임계 + sticky-K(연속 일치) 로 오인식 차단.
    [출구] latch(hold_s 동안 반환) + refractory(이후 재트리거 차단).
    슬라이딩 윈도우라 한 발화가 자연히 여러 윈도우에 걸쳐 sticky-K 를 채운다
    (사용자는 한 번만 말함).

전처리는 학습과 공유: kws.audio_features.wav_to_logmel (파라미터 잠금).
모델 인덱스 순서 / Sign 매핑은 kws/configs/labels.json 단일 소스.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from .sign_detector import Sign  # enum 재사용 (단일 정의처)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, "configs", "voice_detector.json")
DEFAULT_LABELS_PATH = os.path.join(PROJECT_DIR, "kws", "configs", "labels.json")


# In-code 기본값 — JSON 미존재/파싱실패 시 fallback (sign_detector 와 동일 패턴).
_DEFAULTS = {
    "mic_device": 0,          # K66 USB = sounddevice index 0
    "conf_threshold": 0.85,   # softmax 최고 확률 임계 (이하 → NONE)
    "sticky_k": 2,            # 연속 N 윈도우 같은 라벨이어야 latch (오인식 차단)
    "vad_rms_floor": 0.015,   # RMS 이 값 미만이면 무음 → 추론 스킵 (NONE)
    "hop_s": 0.25,            # 추론 주기 (윈도우 슬라이드 간격)
    "hold_s": 0.6,            # latch 유지 시간 — FSM 이 확실히 한 번 보게
    "refractory_s": 1.5,      # 발화 직후 재트리거 차단 (꼬리/잔향 방어)
}


def _strip_meta(d):
    if isinstance(d, dict):
        return {k: _strip_meta(v) for k, v in d.items() if not k.startswith("_")}
    return d


def load_config(json_path: Optional[str] = None) -> Dict:
    """configs/voice_detector.json → _DEFAULTS 와 merge. 없으면 기본값."""
    path = json_path or DEFAULT_CONFIG_PATH
    cfg = dict(_DEFAULTS)
    if not os.path.exists(path):
        return cfg
    try:
        with open(path) as f:
            raw = _strip_meta(json.load(f))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[voice_detector] config JSON 로드 실패 ({path}): {e}")
        return cfg
    for k, v in raw.items():
        if k in cfg and isinstance(v, (int, float)):
            cfg[k] = v
        elif k == "mic_device":
            cfg[k] = int(v)
    return cfg


def load_labels(path: Optional[str] = None) -> Tuple[List[str], Dict[str, Sign]]:
    """labels.json → (index→label 리스트, label→Sign 매핑).

    'labels' 배열 순서 = 모델 출력 인덱스 순서 (학습과 동일 계약).
    'label_to_sign' 의 값은 Sign enum 이름 (예: "TURN_LEFT").
    """
    p = path or DEFAULT_LABELS_PATH
    with open(p) as f:
        cfg = json.load(f)
    labels = list(cfg["labels"])
    raw_map = cfg["label_to_sign"]
    label_to_sign: Dict[str, Sign] = {}
    for label, sign_name in raw_map.items():
        try:
            label_to_sign[label] = Sign[sign_name]
        except KeyError:
            print(f"[voice_detector] 알 수 없는 Sign 이름: {sign_name} (label={label})")
            label_to_sign[label] = Sign.NONE
    return labels, label_to_sign


class VoiceDetector:
    """마이크 KWS → (Sign, conf). SignDetector 호환 drop-in.

    model_path=None 또는 파일 없음 / 마이크 열기 실패 → stub 모드
    (스레드 미가동, 항상 Sign.NONE). autodrive 는 그대로 돌고 FSM 테스트는
    브라우저 sign-injection 으로 가능.

    개별 인자 (conf_threshold/sticky_k/...) 명시 시 JSON 값 override.
    """

    def __init__(self,
                 model_path: Optional[str] = None,
                 mic_device: Optional[int] = None,
                 device: str = "cuda",
                 config_path: Optional[str] = None,
                 labels_path: Optional[str] = None,
                 conf_threshold: Optional[float] = None,
                 sticky_k: Optional[int] = None,
                 vad_rms_floor: Optional[float] = None,
                 hop_s: Optional[float] = None,
                 hold_s: Optional[float] = None,
                 refractory_s: Optional[float] = None,
                 autostart: bool = True):
        cfg = load_config(config_path)
        self.mic_device = int(mic_device) if mic_device is not None else int(cfg["mic_device"])
        self.conf_threshold = float(conf_threshold) if conf_threshold is not None else float(cfg["conf_threshold"])
        self.sticky_k = max(1, int(sticky_k) if sticky_k is not None else int(cfg["sticky_k"]))
        self.vad_rms_floor = float(vad_rms_floor) if vad_rms_floor is not None else float(cfg["vad_rms_floor"])
        self.hop_s = float(hop_s) if hop_s is not None else float(cfg["hop_s"])
        self.hold_s = float(hold_s) if hold_s is not None else float(cfg["hold_s"])
        self.refractory_s = float(refractory_s) if refractory_s is not None else float(cfg["refractory_s"])
        self._device_pref = device

        self.labels, self.label_to_sign = load_labels(labels_path)

        # ---- SignDetector 호환 속성 (autodrive 가 읽음) ----
        self.last_sign_area_ratio: float = 0.0
        self.last_sign_bbox = None
        self.last_npc_area_ratio: float = 0.0
        self.last_npc_bbox = None
        self.last_detections: List = []

        # ---- latch 상태 (worker 가 갱신, detect 가 읽음) ----
        self._lock = threading.Lock()
        self._latched_sign = Sign.NONE
        self._latched_conf = 0.0
        self._latch_until = 0.0       # monotonic; 이 시점까지 latch 유효
        self._refractory_until = 0.0  # 이 시점까지 새 latch 금지
        self._recent: deque = deque(maxlen=self.sticky_k)  # 최근 후보 라벨

        # ---- 오디오 ring (native rate) ----
        self._ring_lock = threading.Lock()
        self._ring: Optional[np.ndarray] = None
        self._native_sr: Optional[int] = None

        self._model = None
        self._torch = None
        self._wav_to_logmel = None
        self._stop = False
        self._stub = (model_path is None) or (not os.path.exists(model_path))
        self._audio_thread: Optional[threading.Thread] = None
        self._kws_thread: Optional[threading.Thread] = None

        if self._stub:
            why = "model_path=None" if model_path is None else f"파일 없음 ({model_path})"
            print(f"[voice_detector] STUB 모드 ({why}) — 항상 Sign.NONE")
            return

        try:
            self._load_model(model_path)
        except Exception as e:
            print(f"[voice_detector] 모델 로드 실패 ({e}) → STUB 모드")
            self._stub = True
            return

        if autostart:
            self.start()

    # ------------------------------------------------------------------
    # 모델 로드
    # ------------------------------------------------------------------
    def _load_model(self, model_path: str):
        """체크포인트 로더 — 3가지 형식 지원:
          1. TorchScript (.pt/.ts) — torch.jit.load
          2. Full nn.Module pickle — torch.save(model, ...)
          3. 체크포인트 dict {"state_dict", "cfg", "labels"} — train_kws/train_kws_cv 출력.
             cfg 로 KWSModel 재구성 후 state_dict 로드. labels 도 갱신.
        모델 입력 계약: (B, 1, N_MELS, N_FRAMES) → logits (B, n_labels).
        """
        import torch
        from kws.audio_features import wav_to_logmel

        self._torch = torch
        self._wav_to_logmel = wav_to_logmel

        want_cuda = (self._device_pref == "cuda") and torch.cuda.is_available()
        self.device = torch.device("cuda" if want_cuda else "cpu")

        try:
            model = torch.jit.load(model_path, map_location=self.device)
            print(f"[voice_detector] TorchScript 로드: {model_path}")
        except Exception:
            obj = torch.load(model_path, map_location="cpu", weights_only=False)
            if isinstance(obj, torch.nn.Module):
                model = obj
                print(f"[voice_detector] nn.Module pickle 로드: {model_path}")
            elif isinstance(obj, dict) and "state_dict" in obj:
                # train_kws/train_kws_cv 체크포인트 — cfg 로 재구성
                from kws.model_kws import build_model
                cfg = obj.get("cfg", {})
                ckpt_labels = obj.get("labels")
                if ckpt_labels:
                    # 체크포인트 labels 가 우선 (인덱스 순서 일치 보장)
                    self.labels = list(ckpt_labels)
                n_classes = len(self.labels)
                model = build_model(cfg, n_classes)
                model.load_state_dict(obj["state_dict"])
                extra = []
                for k in ("cv_mean", "cv_std", "test_acc"):
                    if k in obj:
                        extra.append(f"{k}={obj[k]:.3f}")
                meta = "  ".join(extra) if extra else ""
                print(f"[voice_detector] checkpoint dict 로드: {model_path}  "
                      f"arch={cfg.get('arch','?')}  {meta}")
            else:
                raise RuntimeError(
                    f"알 수 없는 모델 형식: {type(obj).__name__}. "
                    "TorchScript, full nn.Module, 또는 "
                    "{'state_dict','cfg','labels'} 체크포인트 dict 필요."
                )
        model.eval().to(self.device)
        self._model = model

    # ------------------------------------------------------------------
    # 스레드 제어
    # ------------------------------------------------------------------
    def start(self):
        if self._stub or self._audio_thread is not None:
            return
        self._audio_thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._kws_thread = threading.Thread(target=self._kws_loop, daemon=True)
        self._audio_thread.start()
        self._kws_thread.start()

    def close(self):
        self._stop = True

    # ------------------------------------------------------------------
    # 오디오 캡처 (native rate ring 채움)
    # ------------------------------------------------------------------
    def _audio_loop(self):
        try:
            import sounddevice as sd
            from kws.audio_features import DURATION_S
        except Exception as e:
            print(f"[voice_detector] 오디오 init 실패 ({e}) → STUB")
            self._stub = True
            return

        try:
            dev_info = sd.query_devices(self.mic_device, "input")
            native_sr = int(dev_info["default_samplerate"])
        except Exception as e:
            print(f"[voice_detector] 마이크 디바이스 {self.mic_device} 열기 실패 ({e}) → STUB")
            self._stub = True
            return

        self._native_sr = native_sr
        ring_len = int(DURATION_S * native_sr)
        with self._ring_lock:
            self._ring = np.zeros(ring_len, dtype=np.float32)

        def callback(indata, frames, time_info, status):
            if status:
                pass  # overflow 등 — 무시 (KWS 는 소수 드롭에 강건)
            chunk = indata[:, 0].astype(np.float32)
            with self._ring_lock:
                if self._ring is None:
                    return
                n = len(chunk)
                if n >= ring_len:
                    self._ring[:] = chunk[-ring_len:]
                else:
                    self._ring[:-n] = self._ring[n:]
                    self._ring[-n:] = chunk

        try:
            with sd.InputStream(device=self.mic_device, channels=1,
                                samplerate=native_sr, dtype="float32",
                                blocksize=int(self.hop_s * native_sr),
                                callback=callback):
                print(f"[voice_detector] 마이크 스트림 시작 "
                      f"(dev={self.mic_device}, native={native_sr}Hz)")
                while not self._stop:
                    time.sleep(0.1)
        except Exception as e:
            print(f"[voice_detector] 마이크 스트림 오류 ({e}) → STUB")
            self._stub = True

    # ------------------------------------------------------------------
    # KWS 추론 루프 (hop 마다 윈도우 분류 → latch)
    # ------------------------------------------------------------------
    def _kws_loop(self):
        from kws.audio_features import SAMPLE_RATE
        torch = self._torch

        while not self._stop:
            time.sleep(self.hop_s)
            with self._ring_lock:
                if self._ring is None:
                    continue
                native = self._ring.copy()
            native_sr = self._native_sr or SAMPLE_RATE

            # 16 kHz 로 리샘플 (학습 전처리와 동일 rate)
            if native_sr != SAMPLE_RATE:
                from math import gcd
                from scipy.signal import resample_poly
                g = gcd(SAMPLE_RATE, native_sr)
                wav = resample_poly(native, SAMPLE_RATE // g, native_sr // g)
                wav = wav.astype(np.float32)
            else:
                wav = native
            wav = np.clip(wav, -1.0, 1.0)

            now = time.monotonic()

            # ---- [입구 1] VAD: 무음이면 추론 스킵 ----
            rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
            if rms < self.vad_rms_floor:
                self._recent.clear()
                continue

            # ---- 추론 ----
            try:
                feat = self._wav_to_logmel(wav, device=self.device)  # (1, n_mels, frames)
                x = feat.unsqueeze(0)                                  # (1, 1, n_mels, frames)
                with torch.no_grad():
                    logits = self._model(x)
                    probs = torch.softmax(logits, dim=-1)[0]
                conf, idx = float(probs.max()), int(probs.argmax())
            except Exception as e:
                print(f"[voice_detector] 추론 실패: {e}")
                self._recent.clear()
                continue

            label = self.labels[idx] if 0 <= idx < len(self.labels) else "background"

            # ---- [입구 2] conf 임계 + background → 후보 무효 ----
            candidate = label if (conf >= self.conf_threshold and label != "background") else None
            self._recent.append(candidate)

            # ---- [입구 3] sticky-K: 최근 K 윈도우 같은 라벨 ----
            agreed = (
                len(self._recent) == self.sticky_k
                and candidate is not None
                and all(c == candidate for c in self._recent)
            )
            if not agreed:
                continue

            # ---- [출구] refractory 지났으면 latch ----
            with self._lock:
                if now < self._refractory_until:
                    continue
                sign = self.label_to_sign.get(candidate, Sign.NONE)
                if sign == Sign.NONE:
                    continue
                self._latched_sign = sign
                self._latched_conf = conf
                self._latch_until = now + self.hold_s
                self._refractory_until = now + self.hold_s + self.refractory_s
            self._recent.clear()
            print(f"[voice_detector] '{candidate}' -> {sign.name} (conf={conf:.2f})")

    # ------------------------------------------------------------------
    # SignDetector 호환 인터페이스
    # ------------------------------------------------------------------
    def detect(self, cam0_bgr=None, cam1_bgr=None) -> Tuple[Sign, float]:
        """카메라 인자 무시. latch 된 음성 명령을 즉시 반환 (non-blocking).

        latch 유효 구간 동안만 Sign 반환, 그 외 NONE. 부수효과로
        last_sign_* / last_npc_* 갱신 (음성엔 면적/bbox 없으므로 0/None 유지).
        """
        with self._lock:
            if time.monotonic() < self._latch_until:
                sign, conf = self._latched_sign, self._latched_conf
            else:
                sign, conf = Sign.NONE, 0.0
        # 음성 모달리티엔 면적/bbox/NPC 개념 없음 — FSM 의 center 모드로 라우팅됨
        self.last_sign_area_ratio = 0.0
        self.last_sign_bbox = None
        self.last_npc_area_ratio = 0.0
        self.last_npc_bbox = None
        self.last_detections = []
        return sign, conf

    def _raw_detect(self, bgr=None) -> List:
        """with_manual autodrive 의 cam1 시각화 호환 — 음성엔 검출 없음."""
        return []

    @property
    def class_names(self):
        return {i: l for i, l in enumerate(self.labels)}
