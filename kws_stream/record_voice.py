"""
record_voice.py — 명령 음성 수집 (학습 데이터 보강).

학습/추론과 동일한 16kHz mono · 1.5초(N_SAMPLES) 로 녹음해 dataset/voice/<label>/
에 저장한다. 캡처 윈도우는 넉넉히(기본 2.0s) 잡고, 그 안에서 **에너지가 가장 큰
1.5초 구간을 자동 추출**하므로 발화 타이밍이 조금 어긋나도 단어가 잘린다.

억양 변동에 강해지려면 같은 단어를 **억양/속도/세기를 바꿔가며** 여러 번 녹음한다.

사용:
  # green 을 본인 목소리로 40개 보강 (대화형: 들어보고 저장/재녹음)
  python -m kws.record_voice --label green --count 40 --speaker me
  # 빠른 연속 녹음(확인 없이 일정 간격)
  python -m kws.record_voice --label green --count 40 --speaker me --auto
  # 전체 명령 라벨 순회
  python -m kws.record_voice --count 20 --speaker me
  python -m kws.record_voice --list-devices

파일명: <speaker>_<NNN>.wav (기존 번호 뒤에 이어붙임 → 덮어쓰기 없음).
저장 후 재학습: python -m kws.train_stream --config kws/configs/stream.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

import numpy as np

from kws_stream.audio_features import SAMPLE_RATE, N_SAMPLES, rms

VOICE_DIR = os.path.join(PROJECT_DIR, "dataset", "voice")
LABELS_JSON = os.path.join(SCRIPT_DIR, "configs", "labels.json")

INTONATION_TIPS = [
    "평서문처럼 담담하게", "질문하듯 끝을 올려", "강하게 또박또박",
    "조금 빠르게", "조금 느리게", "평소 말투로",
]


def load_label_info():
    with open(LABELS_JSON, encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg["labels"], cfg.get("korean_prompt", {})


def best_window(audio, n=N_SAMPLES):
    """캡처 오디오에서 에너지가 가장 큰 n 샘플 구간을 추출(없으면 zero-pad)."""
    audio = np.asarray(audio, np.float32).flatten()
    if len(audio) <= n:
        return np.pad(audio, (0, n - len(audio)))
    e = audio.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(e)])
    hop = 160
    best_i, best_e = 0, -1.0
    for i in range(0, len(audio) - n + 1, hop):
        we = csum[i + n] - csum[i]
        if we > best_e:
            best_e, best_i = we, i
    return audio[best_i:best_i + n].astype(np.float32)


def next_index(out_dir, speaker):
    os.makedirs(out_dir, exist_ok=True)
    i = 0
    while os.path.exists(os.path.join(out_dir, f"{speaker}_{i:03d}.wav")):
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=None,
                    help="녹음할 라벨(생략 시 background 제외 전체 명령 순회)")
    ap.add_argument("--count", type=int, default=30, help="라벨당 녹음 개수")
    ap.add_argument("--speaker", default="user", help="파일명 접두사(화자)")
    ap.add_argument("--capture-seconds", type=float, default=2.0,
                    help="캡처 윈도우(이 안에서 1.5초 자동 추출)")
    ap.add_argument("--out", default=VOICE_DIR)
    ap.add_argument("--device", default=None, help="입력 오디오 장치 index/이름")
    ap.add_argument("--auto", action="store_true",
                    help="확인 없이 일정 간격으로 연속 녹음")
    ap.add_argument("--no-playback", action="store_true", help="녹음 후 재생 끔")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    import sounddevice as sd
    import soundfile as sf

    if args.list_devices:
        print(sd.query_devices())
        return

    labels, prompts = load_label_info()
    if args.label:
        if args.label not in labels:
            print(f"[error] 알 수 없는 라벨 '{args.label}' (가능: {labels})")
            return
        targets = [args.label]
    else:
        targets = [l for l in labels if l != "background"]

    cap = int(args.capture_seconds * SAMPLE_RATE)
    print(f"[record] speaker={args.speaker}  labels={targets}  count/label={args.count}")
    print(f"  16kHz mono, 캡처 {args.capture_seconds:.1f}s → 1.5s 자동추출. "
          f"같은 단어를 억양/속도 바꿔가며!\n")

    for label in targets:
        out_dir = os.path.join(args.out, label)
        prompt = prompts.get(label, label)
        idx = next_index(out_dir, args.speaker)
        print(f"\n===== '{label}'  말할 단어: 「{prompt}」  "
              f"(시작 번호 {args.speaker}_{idx:03d}) =====")
        done = 0
        while done < args.count:
            tip = INTONATION_TIPS[done % len(INTONATION_TIPS)]
            print(f"[{label} {done+1}/{args.count}] 억양: {tip}", flush=True)
            if not args.auto:
                cmd = input("  Enter=녹음 시작 / s=건너뛰기 / q=이 라벨 종료: ").strip().lower()
                if cmd == "q":
                    break
                if cmd == "s":
                    continue
            else:
                for k in (3, 2, 1):
                    print(f"   {k}...", end=" ", flush=True); time.sleep(0.5)
                print("말하세요!", flush=True)

            # K66 등 16kHz 미지원 USB 마이크 대응: 디바이스 네이티브 sr 로 받아
            # 16kHz 로 리샘플 (record_voice 의 결과 wav 는 항상 16kHz).
            try:
                _info = sd.query_devices(args.device, "input")
                _native_sr = int(_info["default_samplerate"])
            except Exception:
                _native_sr = SAMPLE_RATE
            if _native_sr != SAMPLE_RATE:
                from math import gcd
                from scipy.signal import resample_poly
                _g = gcd(SAMPLE_RATE, _native_sr)
                _up, _down = SAMPLE_RATE // _g, _native_sr // _g
                _cap_native = int(cap * _native_sr / SAMPLE_RATE)
                rec = sd.rec(_cap_native, samplerate=_native_sr, channels=1,
                             dtype="float32", device=args.device)
                sd.wait()
                rec = resample_poly(rec[:, 0], _up, _down).astype("float32")
                rec = np.clip(rec, -1.0, 1.0).reshape(-1, 1)
            else:
                rec = sd.rec(cap, samplerate=SAMPLE_RATE, channels=1,
                             dtype="float32", device=args.device)
                sd.wait()
            clip = best_window(rec[:, 0])
            level = rms(clip)
            if level < 0.01:
                print(f"   ⚠ 소리가 너무 작습니다(rms={level:.4f}). 다시 녹음하세요.")
                if not args.auto:
                    continue

            if not args.no_playback:
                sd.play(clip, SAMPLE_RATE); sd.wait()

            if not args.auto:
                cmd = input(f"   [Enter]=저장(rms={level:.3f}) / r=다시 / q=종료: ").strip().lower()
                if cmd == "r":
                    continue
                if cmd == "q":
                    break

            path = os.path.join(out_dir, f"{args.speaker}_{idx:03d}.wav")
            sf.write(path, clip, SAMPLE_RATE, subtype="PCM_16")
            print(f"   저장 → {os.path.relpath(path, PROJECT_DIR)}")
            idx += 1; done += 1
        print(f"  '{label}' {done}개 저장 완료.")

    print("\n[record] 끝. 재학습: python -m kws.train_stream --config kws/configs/stream.json")


if __name__ == "__main__":
    main()
