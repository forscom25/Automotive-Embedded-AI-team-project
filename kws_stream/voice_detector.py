"""
voice_detector.py — 실시간 스트리밍 KWS 추론 → state machine 이벤트.

StreamingKWS(causal DS-TCN) 체크포인트를 로드해 마이크/파일 오디오를 끊김 없이
처리하고, 명령이 끝나는 순간 **하나의 명령 이벤트**를 state machine 으로 전달한다.

파이프라인:
  마이크(16kHz) → ring buffer(context_seconds)
    → 에너지 게이트(무음 skip)
    → log-mel + 고정 CMVN
    → StreamingKWS → 프레임별 sigmoid posterior
    → 최근 프레임 peak → EMA 스무딩
    → threshold 상향 교차 + refractory(중복 억제)
    → {label, sign, confidence, time}  →  on_event(state machine)

background 는 별도 클래스가 아니라 "모든 posterior 가 낮음" = 무발화로 처리.

사용:
  # 마이크 실시간
  python -m kws.voice_detector --weights weights/kws_stream_deploy.pth
  # wav 파일로 검증(마이크 없이)
  python -m kws.voice_detector --weights weights/kws_stream_deploy.pth --simulate test.wav
  # 입력 장치 목록
  python -m kws.voice_detector --list-devices

state machine 연동: StreamingKWSDetector(on_event=...) 콜백에 함수를 넘기면
이벤트 dict 를 그대로 받는다. 아래 ExampleStateMachine 참고.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import torch

from kws_stream.audio_features import (
    wav_to_logmel_seq, apply_cmvn, rms, load_wav, SAMPLE_RATE, HOP_LENGTH,
)
from kws_stream.model_kws import build_streaming_model

DEFAULT_WEIGHTS = os.path.join(PROJECT_DIR, "weights", "kws_stream_deploy.pth")


class StreamingKWSDetector:
    """프레임 동기 스트리밍 검출기. process(chunk) 를 hop 단위로 반복 호출.

    파라미터(현장 튜닝):
      threshold     : 발화 임계 posterior (None → 체크포인트 값)
      release       : 엔벨로프 감쇠 계수(0~1). 클수록 오래 유지(노이즈 immune ↑/반응 느림).
      refractory_s  : 발화 후 같은 명령 재발화 금지 시간(초)
      energy_thresh : 이보다 조용하면 모델 skip (무음 오발화/연산 절감)
      peak_window_s : 매 hop 최근 몇 초의 posterior peak 를 점수로 볼지

    검출은 fast-attack / slow-release 엔벨로프로 한다. 모델은 단어 완료 순간에만
    짧게 확신 spike(≈1.0)를 내므로, 대칭 EMA 는 그 짧은 spike 에서 임계를 못 넘어
    놓친다. 엔벨로프는 spike 를 즉시 반영(attack)하고 천천히 감쇠(release)한다.
    """

    def __init__(self, ckpt_path, device="cpu", threshold=None, on_event=None,
                 release=0.8, refractory_s=1.0, energy_thresh=0.01,
                 peak_window_s=0.5, gate_window_s=0.3, gate_hangover_s=0.25,
                 debug=False):
        ck = torch.load(ckpt_path, map_location=device)
        self.commands = ck["commands"]
        self.label_to_sign = ck["label_to_sign"]
        self.model = build_streaming_model(ck["model_cfg"], n_commands=len(self.commands)).to(device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.mean = torch.tensor(ck["cmvn"]["mean"], dtype=torch.float32)
        self.std = torch.tensor(ck["cmvn"]["std"], dtype=torch.float32)

        feat = ck.get("feat", {})
        self.sr = int(feat.get("sample_rate", SAMPLE_RATE))
        self.hop_length = int(feat.get("hop_length", HOP_LENGTH))
        self.context = int(feat.get("context_seconds", 1.5) * self.sr)
        self.device = device

        thr0 = threshold if threshold is not None else ck.get("threshold", 0.6)
        self.thr = np.full(len(self.commands), float(thr0), np.float32)
        self.on_event = on_event or self._print_event

        self.release = release
        self.refractory = refractory_s
        self.energy_thresh = energy_thresh
        self.peak_frames = max(1, int(peak_window_s * self.sr / self.hop_length))
        # 게이트: 마지막 hop 대신 더 긴 윈도우의 RMS + hangover 로 단어 내부의
        # 짧은 저에너지 구간(예: '초록불' 음절 사이)에서 깜빡이지 않게 한다.
        self.gate_samples = max(1, int(gate_window_s * self.sr))
        self.gate_hangover = gate_hangover_s
        self.debug = debug
        self.reset()

    def reset(self):
        self.ring = np.zeros(self.context, np.float32)
        self.env = np.zeros(len(self.commands), np.float32)
        self.prev_above = np.zeros(len(self.commands), bool)
        self.last_fire = np.full(len(self.commands), -1e9, np.float32)
        self.last_voice_t = -1e9
        self.t = 0.0

    def set_threshold(self, label, value):
        self.thr[self.commands.index(label)] = float(value)

    @staticmethod
    def _print_event(ev):
        print(f"  ▶ [{ev['time']:7.2f}s] {ev['sign']:<12} "
              f"(label={ev['label']}, conf={ev['confidence']:.2f})", flush=True)

    def _print_meter(self, energy, gated):
        """디버그용 실시간 미터: 클래스별 추론 %(envelope) + 에너지/게이트 + top."""
        top = int(self.env.argmax())
        cells = " ".join(f"{c[:4]}:{self.env[i] * 100:3.0f}%"
                         for i, c in enumerate(self.commands))
        tag = "GATE" if gated else " ON "
        mark = "<<<" if (not gated and self.env[top] > self.thr[top]) else "   "
        print(f"\r[{tag} E={energy:.3f}] {cells} | top={self.commands[top]:>10}"
              f" {self.env[top] * 100:3.0f}% {mark}", end="", flush=True)

    @torch.no_grad()
    def process(self, chunk):
        """오디오 chunk(np float32) 1개를 처리. 발화 시 이벤트 dict 반환(없으면 None)."""
        chunk = np.asarray(chunk, np.float32).flatten()
        m = len(chunk)
        if m == 0:
            return None
        if m >= self.context:
            self.ring = chunk[-self.context:].copy()
        else:
            self.ring = np.concatenate([self.ring[m:], chunk])
        self.t += m / self.sr

        # ---- 에너지 게이트 (긴 윈도우 RMS + hangover 로 단어 내부 dip 무시) ----
        energy = rms(self.ring[-min(self.gate_samples, self.context):])
        if energy >= self.energy_thresh:
            self.last_voice_t = self.t
        active = (self.t - self.last_voice_t) < self.gate_hangover
        if not active:
            self.env *= self.release
            self.prev_above = self.env > self.thr
            if self.debug:
                self._print_meter(energy, gated=True)
            return None

        feat = wav_to_logmel_seq(self.ring, device=self.device)   # (N_MELS, T)
        feat = apply_cmvn(feat, self.mean, self.std)
        logits = self.model(feat.unsqueeze(0))                    # (1, T, C)
        prob = torch.sigmoid(logits[0])                           # (T, C)
        score = prob[-self.peak_frames:].max(dim=0).values.cpu().numpy()   # (C,)

        # fast-attack / slow-release 엔벨로프 (대칭 EMA 는 짧은 spike 를 놓침)
        self.env = np.maximum(score, self.env * self.release)
        above = self.env > self.thr

        # 임계 상향-교차 + refractory 통과한 명령 중 가장 강한 것 1개만 발화
        cands = [c for c in range(len(self.commands))
                 if above[c] and not self.prev_above[c]
                 and (self.t - self.last_fire[c]) > self.refractory]
        ev = None
        if cands:
            c = max(cands, key=lambda i: self.env[i])
            self.last_fire[c] = self.t
            label = self.commands[c]
            ev = {
                "label": label,
                "sign": self.label_to_sign.get(label, label.upper()),
                "confidence": float(self.env[c]),
                "time": round(self.t, 3),
            }
            if self.debug:
                print()                      # 미터 줄을 끊고 이벤트를 깨끗이 출력
            self.on_event(ev)
        self.prev_above = above
        if self.debug:
            self._print_meter(energy, gated=False)
        return ev


class ExampleStateMachine:
    """state machine 연동 예시. on_event 콜백으로 연결해 쓴다."""

    def __init__(self):
        self.current = "IDLE"

    def __call__(self, ev):
        sign = ev["sign"]
        print(f"    [STATE] {self.current} --({sign})--> ", end="")
        self.current = sign if sign != "NONE" else self.current
        print(self.current, flush=True)


def run_file(det, path, hop_s, pad_context=True):
    """wav 파일을 hop 단위로 흘려보내며 검출(마이크 없이 검증).

    pad_context: 단어 앞뒤에 약한 ambient 를 덧대 **연속 마이크**를 모사한다.
      causal 모델은 좌측 컨텍스트가 필요한데, reset 직후 0 컨텍스트는 실제
      마이크엔 없는 인공 조건이라 클립 앞쪽 단어를 억제한다. 실제 사용과
      맞추려면 패딩이 필요(짧은 단일 클립 검증용 보정).
    """
    audio = load_wav(path)                 # 16kHz mono (필요시 리샘플)
    if pad_context:
        lead = np.random.randn(det.context).astype(np.float32) * 0.003
        trail = np.random.randn(int(0.6 * det.sr)).astype(np.float32) * 0.003
        audio = np.concatenate([lead, audio, trail])
    hop = int(hop_s * det.sr)
    print(f"[simulate] {path}  ({len(audio)/det.sr:.2f}s, hop={hop_s*1000:.0f}ms)")
    det.reset()
    for i in range(0, len(audio), hop):
        det.process(audio[i:i + hop])
    print("\n[simulate] 완료." if det.debug else "[simulate] 완료.")


def run_mic(det, hop_s, device=None):
    """마이크 실시간 검출. Ctrl+C 로 종료.

    K66 등 16kHz 미지원 USB 마이크 대비: 디바이스 네이티브 sr 로 받아 16kHz 로
    리샘플 (scipy.signal.resample_poly).
    """
    import queue
    from math import gcd
    import sounddevice as sd
    from scipy.signal import resample_poly

    # 디바이스 네이티브 sr 조회 (지정 X 면 기본 입력)
    dev_idx = sd.default.device[0] if device is None else device
    try:
        info = sd.query_devices(dev_idx, "input")
        native_sr = int(info["default_samplerate"])
    except Exception:
        native_sr = det.sr

    target_sr = det.sr
    resample_needed = (native_sr != target_sr)
    if resample_needed:
        g = gcd(target_sr, native_sr)
        up, down = target_sr // g, native_sr // g
        print(f"[mic] 네이티브 {native_sr}Hz → {target_sr}Hz 리샘플 (up={up}, down={down})")

    # 네이티브 sr 기준 blocksize (리샘플 후 hop 길이는 target_sr 기준 hop_s 와 일치)
    hop_native = int(hop_s * native_sr)
    q = queue.Queue()

    def cb(indata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        chunk = indata[:, 0].astype("float32")
        if resample_needed:
            chunk = resample_poly(chunk, up, down).astype("float32")
        q.put(chunk)

    print(f"[mic] 듣는 중... (hop={hop_s*1000:.0f}ms, commands={det.commands})  Ctrl+C 종료")
    det.reset()
    with sd.InputStream(samplerate=native_sr, channels=1, blocksize=hop_native,
                        dtype="float32", device=device, callback=cb):
        try:
            while True:
                det.process(q.get())
        except KeyboardInterrupt:
            print("\n[mic] 종료.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--simulate", default=None, help="wav 파일 경로(마이크 대신 파일 검증)")
    ap.add_argument("--threshold", type=float, default=None, help="모든 명령 공통 임계 override")
    ap.add_argument("--class-threshold", nargs="*", default=None, metavar="LABEL=VAL",
                    help="클래스별 임계 (예: --class-threshold right=0.5 stop=0.7). "
                         "--threshold(전역) 적용 후 해당 클래스만 덮어씀")
    ap.add_argument("--thresholds-config", default=None,
                    help="클래스별 임계 JSON 경로 (기본: kws/configs/thresholds.json 자동 로드)")
    ap.add_argument("--no-thresholds-config", action="store_true",
                    help="thresholds.json 자동 로드 끔")
    ap.add_argument("--hop", type=float, default=0.12, help="판정 주기(초)")
    ap.add_argument("--device", default="cpu", help="torch device (cpu/cuda)")
    ap.add_argument("--audio-device", default=None, help="입력 오디오 장치 index/이름")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--state-machine", action="store_true",
                    help="ExampleStateMachine 으로 이벤트 라우팅")
    ap.add_argument("--debug", action="store_true",
                    help="매 hop 클래스별 추론 %% 실시간 미터 출력(디버깅)")
    ap.add_argument("--energy-thresh", type=float, default=None,
                    help="에너지 게이트 임계 (환경 잡음 바닥에 맞춰 조정)")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    if not os.path.exists(args.weights):
        print(f"[error] 가중치 없음: {args.weights}\n  먼저 train_stream.py 로 학습하세요.")
        return

    on_event = ExampleStateMachine() if args.state_machine else None
    det_kw = {} if args.energy_thresh is None else {"energy_thresh": args.energy_thresh}
    det = StreamingKWSDetector(args.weights, device=args.device,
                               threshold=None, on_event=on_event,
                               debug=args.debug, **det_kw)

    # ---- 임계 적용 (낮은 우선순위 → 높은 순) ----
    #   ckpt 기본  <  thresholds.json  <  --threshold(전역)  <  --class-threshold
    cfg_path = args.thresholds_config or os.path.join(SCRIPT_DIR, "configs", "thresholds.json")
    if not args.no_thresholds_config and os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            tc = json.load(f)
        if tc.get("default") is not None:
            det.thr[:] = float(tc["default"])
        for label, v in (tc.get("per_class") or {}).items():
            if label in det.commands:
                det.set_threshold(label, float(v))
            elif not label.startswith("_"):
                print(f"[warn] thresholds.json 알 수 없는 클래스 '{label}'")
        print(f"[detector] thresholds.json 로드: {os.path.basename(cfg_path)}")

    if args.threshold is not None:
        det.thr[:] = float(args.threshold)
    for pair in (args.class_threshold or []):
        if "=" not in pair:
            print(f"[warn] --class-threshold 형식은 LABEL=VAL: '{pair}'"); continue
        label, val = pair.split("=", 1)
        if label not in det.commands:
            print(f"[warn] 알 수 없는 클래스 '{label}' (가능: {det.commands})"); continue
        det.set_threshold(label, float(val))

    thr_map = {c: round(float(t), 2) for c, t in zip(det.commands, det.thr)}
    print(f"[detector] thr={thr_map}  context={det.context/det.sr:.2f}s")

    if args.simulate:
        run_file(det, args.simulate, args.hop)
    else:
        run_mic(det, args.hop, device=args.audio_device)


if __name__ == "__main__":
    main()
