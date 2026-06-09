"""
mic_test.py — 학습된 KWS 모델을 마이크 입력으로 직접 테스트.

말하면 모델이 7클래스 확률을 어떻게 내는지 실시간으로 본다.
(voice_detector 통합 전, 모델 단독 동작 확인용.)

사용:
  # ENTER 누르고 말하기 (1.5초 녹음 → 예측)
  python3 -m kws.mic_test --device 0

  # 상시 청취 (1.5초 윈도우 반복, 자동 예측)
  python3 -m kws.mic_test --device 0 --stream

옵션:
  --model   기본 weights/kws_legacy_stage7.pth
  --device  마이크 sounddevice 인덱스 (K66 = 0)
  --thresh  confidence 임계 (기본 0.5) — 이 미만이면 NONE(무시)로 표시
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

from kws.audio_features import wav_to_logmel, SAMPLE_RATE, DURATION_S
from kws.model_kws import build_model
from kws.record_voice import record_clip, audio_metrics

LABELS_JSON = os.path.join(SCRIPT_DIR, "configs", "labels.json")

C_RESET = "\033[0m"; C_BOLD = "\033[1m"; C_DIM = "\033[2m"
C_GREEN = "\033[32m"; C_YELLOW = "\033[33m"; C_RED = "\033[31m"; C_CYAN = "\033[36m"


def load_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    labels = ckpt["labels"]
    model = build_model(ckpt["cfg"], n_classes=len(labels))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, labels, ckpt["cfg"]


def load_label_to_sign():
    with open(LABELS_JSON) as f:
        cfg = json.load(f)
    return cfg.get("label_to_sign", {}), cfg.get("korean_prompt", {})


@torch.no_grad()
def predict(model, audio):
    mel = wav_to_logmel(audio).unsqueeze(0)        # (1,1,64,151)
    prob = model(mel).softmax(1)[0].numpy()
    return prob


def show(prob, labels, l2s, kor, thresh):
    order = np.argsort(prob)[::-1]
    top = order[0]
    top_label = labels[top]; top_conf = float(prob[top])
    print(f"\n  {C_DIM}분포:{C_RESET}")
    for i in order:
        bar = "█" * int(prob[i] * 30)
        mark = C_BOLD + "►" + C_RESET if i == top else " "
        kr = kor.get(labels[i], "")
        print(f"   {mark} {labels[i]:11}{kr:8} {prob[i]*100:5.1f}% {C_CYAN}{bar}{C_RESET}")
    sign = l2s.get(top_label, "NONE")
    if top_conf >= thresh and top_label != "background":
        print(f"  → {C_GREEN}{C_BOLD}{top_label}{C_RESET} "
              f"(conf {top_conf:.2f} ≥ {thresh}) → 주입 Sign.{sign}")
    else:
        why = "background" if top_label == "background" else f"conf<{thresh}"
        print(f"  → {C_YELLOW}NONE (무시){C_RESET}  [{why}]  "
              f"(top={top_label} {top_conf:.2f})")


def stream_loop(model, labels, l2s, device, thresh, hop_s, sticky,
                gate=None, calib_s=1.0):
    """상시 청취 — 에너지 게이트 + peak-hold.

    학습 데이터는 '정렬된 1.5초 단어 클립' 이라, 무조건 매 창을 분류하면
    무음/반쪽 단어 창이 noise 를 만든다. 그래서:
      1) 말소리(에너지) 가 떠 있는 '발화 구간' 만 분류
      2) 발화 구간 중 confidence 최고 창 (= 단어가 가장 잘 정렬된 순간) 을 기억
      3) 발화가 끝나면 그 peak 예측을 1 회 발사
    → push-to-record 의 '깨끗한 정렬 창' 을 실시간에서 자동 선택.
    """
    import collections
    import threading
    import sounddevice as sd
    from math import gcd
    from scipy.signal import resample_poly

    info = sd.query_devices(device, "input")
    native_sr = int(info["default_samplerate"])
    buf_len = int(DURATION_S * native_sr)
    g = gcd(SAMPLE_RATE, native_sr); up, down = SAMPLE_RATE // g, native_sr // g

    dq = collections.deque(maxlen=buf_len)
    lock = threading.Lock()

    def cb(indata, frames, t, status):
        with lock:
            dq.extend(indata[:, 0])

    def latest_audio():
        with lock:
            if len(dq) < buf_len:
                return None
            raw = np.array(dq, dtype=np.float32)
        a = resample_poly(raw, up, down).astype(np.float32)
        return np.clip(a, -1.0, 1.0)

    print(f"\n  {C_CYAN}{C_BOLD}상시 청취 (에너지 게이트 + peak-hold){C_RESET} — Ctrl+C 종료.")
    sil_hops = max(2, int(round(0.25 / hop_s)))     # ~0.25s 무음이면 발화 종료

    with sd.InputStream(samplerate=native_sr, channels=1, device=device,
                        dtype="float32", callback=cb, blocksize=int(hop_s * native_sr)):
        # ---- 잡음 바닥 캘리브레이션 (조용히) ----
        print(f"  {C_DIM}잡음 바닥 측정 {calib_s:.0f}s... 조용히 해주세요{C_RESET}", flush=True)
        t_end = time.monotonic() + calib_s; rms_samples = []
        while time.monotonic() < t_end:
            time.sleep(hop_s); a = latest_audio()
            if a is not None:
                rms_samples.append(float(np.sqrt((a ** 2).mean())))
        floor = float(np.median(rms_samples)) if rms_samples else 0.01
        gate_on = gate if gate is not None else max(0.015, floor * 3.0)
        gate_off = gate_on * 0.6
        print(f"  {C_DIM}floor={floor:.4f}  gate_on={gate_on:.4f}  hop={hop_s}s  "
              f"thresh={thresh}{C_RESET}")
        print(f"  {C_BOLD}말하세요 →{C_RESET}\n")

        in_utt = False
        peak_label, peak_conf = None, 0.0
        sil_run = 0
        last_live = ""
        try:
            while True:
                time.sleep(hop_s)
                a = latest_audio()
                if a is None:
                    continue
                rms = float(np.sqrt((a ** 2).mean()))
                speech = rms > (gate_off if in_utt else gate_on)

                if not in_utt:
                    # 적응형 바닥 갱신 (조용할 때만)
                    if not speech:
                        floor = 0.95 * floor + 0.05 * rms
                        gate_on = gate if gate is not None else max(0.015, floor * 3.0)
                        gate_off = gate_on * 0.6
                    live = f"  {C_DIM}…대기  rms={rms:.3f} (gate {gate_on:.3f}){C_RESET}    "
                    if live != last_live:
                        print("\r" + live, end="", flush=True); last_live = live
                    if speech:                          # 발화 시작
                        in_utt = True; peak_label, peak_conf = None, 0.0; sil_run = 0
                    continue

                # ---- 발화 중: 분류 + peak 갱신 ----
                prob = predict(model, a)
                top = int(prob.argmax()); tl = labels[top]; conf = float(prob[top])
                if tl != "background" and conf > peak_conf:
                    peak_label, peak_conf = tl, conf
                print(f"\r  {C_YELLOW}● 발화중{C_RESET} rms={rms:.3f}  "
                      f"창예측 {tl:10} {conf*100:3.0f}%  "
                      f"peak {str(peak_label):10} {peak_conf*100:3.0f}%   ",
                      end="", flush=True); last_live = ""

                sil_run = sil_run + 1 if not speech else 0
                if sil_run >= sil_hops:                 # 발화 종료 → 판정
                    in_utt = False
                    if peak_label is not None and peak_conf >= thresh:
                        sign = l2s.get(peak_label, "NONE")
                        print(f"\r  {C_GREEN}{C_BOLD}►► {peak_label.upper():11}{C_RESET} "
                              f"{peak_conf*100:4.0f}%  → 주입 {C_BOLD}Sign.{sign}{C_RESET}"
                              + " " * 20)
                    else:
                        pk = f"{peak_label} {peak_conf*100:.0f}%" if peak_label else "—"
                        print(f"\r  {C_YELLOW}· 무시{C_RESET} (peak {pk} < {thresh})"
                              + " " * 20)
        except KeyboardInterrupt:
            print("\n종료.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(PROJECT_DIR, "weights", "kws_legacy_stage9.pth"))
    ap.add_argument("--device", type=int, default=0, help="마이크 sounddevice 인덱스 (K66=0)")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--stream", action="store_true", help="상시 청취 (연속 슬라이딩 윈도우)")
    ap.add_argument("--hop", type=float, default=0.15, help="추론 주기 (초). 작을수록 반응 빠름")
    ap.add_argument("--sticky", type=int, default=2, help="(미사용 예약) 연속 N윈도우")
    ap.add_argument("--gate", type=float, default=None,
                    help="말소리 RMS 게이트 (미지정 시 잡음 바닥 자동 측정)")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"[error] 모델 없음: {args.model}")
        return
    model, labels, cfg = load_model(args.model)
    l2s, kor = load_label_to_sign()
    n_p = sum(p.numel() for p in model.parameters())
    print(f"{C_BOLD}=== KWS 마이크 테스트 ==={C_RESET}")
    print(f"  모델: {os.path.basename(args.model)}  "
          f"(arch={cfg.get('arch')}, {n_p/1e3:.1f}K params)")
    print(f"  클래스: {labels}")
    print(f"  마이크 device={args.device}  thresh={args.thresh}  "
          f"({DURATION_S}s @ {SAMPLE_RATE}Hz)")

    if args.stream:
        stream_loop(model, labels, l2s, args.device, args.thresh, args.hop,
                    args.sticky, gate=args.gate)
        return

    # push-to-record 모드
    print(f"\n  {C_BOLD}ENTER{C_RESET}=녹음(1.5초)   {C_BOLD}q{C_RESET}+ENTER=종료\n")
    while True:
        cmd = input("  ENTER로 녹음 > ").strip().lower()
        if cmd == "q":
            print("종료.")
            break
        print(f"  {C_YELLOW}● 녹음 {DURATION_S}초...{C_RESET}", flush=True)
        audio = record_clip(device=args.device)
        rms, peak, clip = audio_metrics(audio)
        lvl = C_GREEN + "양호" if 0.02 < peak < 0.95 else C_RED + "레벨확인"
        print(f"  {C_DIM}rms={rms:.3f} peak={peak:.3f}{C_RESET}  {lvl}{C_RESET}")
        prob = predict(model, audio)
        show(prob, labels, l2s, kor, args.thresh)


if __name__ == "__main__":
    main()
