"""
KWS 음성 데이터 수집 — Jetson 직접 마이크 녹음.

사용:
  python3 project/kws/record_voice.py --speaker spk1
  python3 project/kws/record_voice.py --speaker spk2 --device 0
  python3 project/kws/record_voice.py --speaker spk1 --target-per-class 50

화면 안내 (한 명령씩 진행):
  === 명령어 1/7: "정지" (label=stop) — 진행 3/50 ===
  [SPACE] 녹음 (1초)  [R] 마지막 다시  [S] 다음 명령어  [P] 이전 명령어  [Q] 종료

녹음:
  16kHz mono S16_LE, 1초.
  파일: dataset/voice/<label>/<speaker>_NNN.wav
  자동 번호 — 기존 파일 다음 번호부터.

추론 환경 (autodrive) 과 동일 마이크 사용 권장 (domain match).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import termios
import tty
from typing import List

import numpy as np
import sounddevice as sd
import soundfile as sf


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)

DATA_ROOT = os.path.join(PROJECT_DIR, "dataset", "voice")
LABELS_JSON = os.path.join(SCRIPT_DIR, "configs", "labels.json")

SAMPLE_RATE = 16000
DURATION_S = 1.5   # 기본 1.5s. --duration 으로 override.
                    # ⚠️ 학습/추론 모두 동일 값 사용해야 함 (mel-spec time 차원).


# ANSI 색 — 콘솔 가독성
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_RED = "\033[31m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_CYAN = "\033[36m"


def load_labels(path=LABELS_JSON):
    with open(path) as f:
        cfg = json.load(f)
    return cfg["labels"], cfg["korean_prompt"]


def list_input_devices():
    """입력 채널 > 0 인 디바이스만 출력."""
    print(f"{C_BOLD}사용 가능한 입력 디바이스:{C_RESET}")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = " (default)" if i == sd.default.device[0] else ""
            print(f"  [{i}] {d['name']:40s}  ch={d['max_input_channels']}  "
                  f"sr={int(d['default_samplerate'])}{mark}")


def next_index(label_dir: str, speaker: str) -> int:
    """기존 파일 중 가장 큰 번호 + 1."""
    if not os.path.isdir(label_dir):
        return 1
    prefix = f"{speaker}_"
    max_n = 0
    for fn in os.listdir(label_dir):
        if not fn.startswith(prefix) or not fn.endswith(".wav"):
            continue
        try:
            n = int(fn[len(prefix):-4])
            if n > max_n:
                max_n = n
        except ValueError:
            continue
    return max_n + 1


def count_samples(label_dir: str, speaker: str) -> int:
    """이 화자가 이 레이블에 이미 녹음한 샘플 수."""
    if not os.path.isdir(label_dir):
        return 0
    prefix = f"{speaker}_"
    return sum(1 for fn in os.listdir(label_dir)
               if fn.startswith(prefix) and fn.endswith(".wav"))


def record_clip(device=None) -> np.ndarray:
    """1초 mono 녹음 → float32 [-1, 1] @ SAMPLE_RATE.

    USB 마이크 (K66 등) 가 16kHz 미지원이면 네이티브로 녹음 후 리샘플링.
    """
    # 디바이스 네이티브 sample rate 조회
    dev_info = sd.query_devices(
        device if device is not None else sd.default.device[0], "input"
    )
    native_sr = int(dev_info["default_samplerate"])

    n_native = int(DURATION_S * native_sr)
    audio = sd.rec(n_native, samplerate=native_sr, channels=1,
                   dtype="float32", device=device)
    sd.wait()
    audio = audio.flatten()

    if native_sr != SAMPLE_RATE:
        # scipy.signal.resample_poly 가 가장 깔끔 (anti-aliasing 포함)
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(SAMPLE_RATE, native_sr)
        up = SAMPLE_RATE // g
        down = native_sr // g
        audio = resample_poly(audio, up, down).astype(np.float32)
    # 리샘플 overshoot 또는 ADC saturate 방어 (WAV 저장 시 클리핑 방지)
    audio = np.clip(audio, -1.0, 1.0)
    return audio


def audio_metrics(audio: np.ndarray):
    """RMS, peak, clip 비율 반환."""
    rms = float(np.sqrt((audio ** 2).mean()))
    peak = float(np.abs(audio).max())
    clip_ratio = float((np.abs(audio) > 0.99).mean())
    return rms, peak, clip_ratio


def level_bar(rms: float, peak: float) -> str:
    """오디오 레벨 시각화."""
    bar_len = 30
    rms_fill = min(bar_len, int(rms * 200))
    peak_fill = min(bar_len, int(peak * 50))
    rms_bar = "█" * rms_fill + "·" * (bar_len - rms_fill)
    if peak > 0.95:
        color = C_RED
    elif peak > 0.5:
        color = C_GREEN
    elif peak > 0.05:
        color = C_YELLOW
    else:
        color = C_DIM
    return f"{color}[{rms_bar}]{C_RESET} RMS={rms:.4f} peak={peak:.3f}"


def signal_ok(rms: float, peak: float, clip_ratio: float) -> str:
    """녹음 품질 한 줄 평."""
    if peak < 0.02:
        return f"{C_RED}⚠ 너무 작음 — 마이크 더 가까이 또는 게인 ↑{C_RESET}"
    if clip_ratio > 0.005:
        return f"{C_RED}⚠ 클리핑 발생 — 마이크 더 멀리 또는 게인 ↓{C_RESET}"
    if peak < 0.1:
        return f"{C_YELLOW}△ 살짝 작음 (괜찮음){C_RESET}"
    return f"{C_GREEN}✓ 양호{C_RESET}"


def getch() -> str:
    """단일 키 입력 (Enter 없이)."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        c = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return c


def print_command_header(i: int, total: int, label: str, korean: str,
                         done: int, target: int):
    print()
    print(f"{C_BOLD}=== 명령어 {i+1}/{total}: "
          f"\"{korean}\" (label={label}) — 진행 {done}/{target} ==={C_RESET}")
    print(f"{C_DIM}[SPACE] 녹음   [R] 마지막 다시   "
          f"[S] 다음   [P] 이전   [Q] 종료{C_RESET}")


def redo_single(speaker: str, spec: str, korean: dict, device):
    """단일 파일 재녹음: spec='label:N' → <label>/<speaker>_NNN.wav 덮어쓰기."""
    try:
        label, idx_str = spec.split(":")
        idx = int(idx_str)
    except ValueError:
        print(f"{C_RED}--redo 형식 오류. 예: stop:40{C_RESET}")
        return
    if label not in korean:
        print(f"{C_RED}알 수 없는 label: {label}. 사용 가능: "
              f"{list(korean.keys())}{C_RESET}")
        return
    label_dir = os.path.join(DATA_ROOT, label)
    os.makedirs(label_dir, exist_ok=True)
    path = os.path.join(label_dir, f"{speaker}_{idx:03d}.wav")

    print(f"{C_BOLD}=== 재녹음: {label} (\"{korean[label]}\") "
          f"#{idx:03d} ==={C_RESET}")
    if os.path.exists(path):
        print(f"{C_DIM}기존 {os.path.basename(path)} 삭제 후 재녹음.{C_RESET}")
    else:
        print(f"{C_YELLOW}기존 파일 없음. 새로 생성.{C_RESET}")
    print(f"{C_DIM}[SPACE] 녹음 시작   [Q] 종료{C_RESET}")

    while True:
        key = getch().lower()
        if key == "q":
            print("취소.")
            return
        if key != " ":
            continue
        if os.path.exists(path):
            os.remove(path)
            print(f"{C_DIM}삭제: {os.path.basename(path)}{C_RESET}")
        print(f"  {C_CYAN}Recording {DURATION_S:.1f}s ...{C_RESET}", flush=True)
        audio = record_clip(device=device)
        rms, peak, clip = audio_metrics(audio)
        print(f"  {level_bar(rms, peak)}   {signal_ok(rms, peak, clip)}")
        sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
        print(f"  {C_GREEN}saved: {os.path.basename(path)}{C_RESET}")
        return


def record_loop(labels: List[str], korean: dict, speaker: str,
                target_per_class: int, device):
    label_idx = 0
    last_audio = None
    last_path = None

    while 0 <= label_idx < len(labels):
        label = labels[label_idx]
        label_dir = os.path.join(DATA_ROOT, label)
        os.makedirs(label_dir, exist_ok=True)
        done = count_samples(label_dir, speaker)

        print_command_header(label_idx, len(labels), label, korean[label],
                             done, target_per_class)

        # 목표 도달 알림
        if done >= target_per_class:
            print(f"{C_GREEN}✓ {label} 목표 ({target_per_class}) 도달. "
                  f"S 로 다음.{C_RESET}")

        key = getch().lower()
        if key == "q":
            print("종료.")
            return
        if key == "s":
            label_idx += 1
            last_audio = None
            continue
        if key == "p":
            label_idx = max(0, label_idx - 1)
            last_audio = None
            continue
        if key == "r":
            if last_audio is None or last_path is None:
                print(f"{C_YELLOW}다시할 마지막 녹음 없음.{C_RESET}")
                continue
            if os.path.exists(last_path):
                os.remove(last_path)
                print(f"{C_DIM}삭제: {os.path.basename(last_path)}{C_RESET}")
            # 같은 label 에서 한 번 더 녹음 (label_idx 유지)
            audio = record_clip(device=device)
            rms, peak, clip = audio_metrics(audio)
            print(f"  {level_bar(rms, peak)}   {signal_ok(rms, peak, clip)}")
            idx = next_index(label_dir, speaker)
            path = os.path.join(label_dir, f"{speaker}_{idx:03d}.wav")
            sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
            print(f"  saved: {os.path.basename(path)}")
            last_audio, last_path = audio, path
            continue
        if key != " ":
            continue

        # SPACE — 녹음
        print(f"  {C_CYAN}Recording {DURATION_S:.1f}s ...{C_RESET}", flush=True)
        audio = record_clip(device=device)
        rms, peak, clip = audio_metrics(audio)
        print(f"  {level_bar(rms, peak)}   {signal_ok(rms, peak, clip)}")

        idx = next_index(label_dir, speaker)
        path = os.path.join(label_dir, f"{speaker}_{idx:03d}.wav")
        sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
        print(f"  saved: {os.path.basename(path)}")
        last_audio, last_path = audio, path

    print()
    print(f"{C_GREEN}{C_BOLD}모든 명령어 진행 완료.{C_RESET}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True,
                    help="화자 식별자 (예: spk1, lee, kim). 파일 이름 prefix.")
    ap.add_argument("--device", type=int, default=None,
                    help="sounddevice 입력 디바이스 index. 미지정 시 기본.")
    ap.add_argument("--target-per-class", type=int, default=50,
                    help="클래스당 목표 샘플 수 (안내용, 강제 X)")
    ap.add_argument("--duration", type=float, default=None,
                    help=f"녹음 길이 (초). 기본 {DURATION_S}. 학습/추론과 일치 필수.")
    ap.add_argument("--list-devices", action="store_true",
                    help="입력 디바이스 목록만 출력하고 종료")
    ap.add_argument("--redo", default=None,
                    help="특정 인덱스 재녹음 후 종료: 'label:N' (예: stop:40)")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.list_devices:
        list_input_devices()
        return
    if args.duration is not None:
        global DURATION_S
        DURATION_S = float(args.duration)

    labels, korean = load_labels()
    os.makedirs(DATA_ROOT, exist_ok=True)

    # 단일 재녹음 모드
    if args.redo:
        try:
            redo_single(args.speaker, args.redo, korean, args.device)
        except KeyboardInterrupt:
            print("\n중단.")
        return

    # 현재 진행 상황 한 번 보여줌
    print(f"{C_BOLD}=== KWS 음성 녹음 ==={C_RESET}")
    print(f"화자: {C_CYAN}{args.speaker}{C_RESET}   목표: 클래스당 "
          f"{args.target_per_class} 샘플")
    print(f"디바이스: {args.device if args.device is not None else '기본'}   "
          f"길이: {DURATION_S}s")
    print()
    print(f"{C_BOLD}현재 진행 상황 (이 화자):{C_RESET}")
    for label in labels:
        d = os.path.join(DATA_ROOT, label)
        n = count_samples(d, args.speaker)
        bar = "█" * min(30, n) + "·" * max(0, min(30, args.target_per_class) - n)
        kor = korean[label]
        mark = C_GREEN + "✓" + C_RESET if n >= args.target_per_class else " "
        print(f"  {mark} {label:12s} ({kor:6s}) {bar} {n}/{args.target_per_class}")
    print()

    try:
        record_loop(labels, korean, args.speaker, args.target_per_class,
                    args.device)
    except KeyboardInterrupt:
        print("\n중단.")


if __name__ == "__main__":
    main()
