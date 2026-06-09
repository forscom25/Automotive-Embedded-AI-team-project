"""
audio_features.py — KWS 공유 오디오 전처리 (log-mel spectrogram).

학습(train_kws.py)과 추론(voice_detector.py)이 **반드시 동일한** 전처리를
쓰도록 한 곳에 모은다. mel-spec 파라미터가 어긋나면 추론이 통째로 실패한다.

의존성 최소화: torchaudio / librosa 없이 순수 torch + numpy 로 구현.
  - torch.stft 로 STFT
  - mel filterbank 행렬은 직접 빌드 (HTK 공식)
  - log + per-utterance 표준화 (마이크 게인 차이에 강건)

입력: 16 kHz mono float32 파형 (numpy 또는 torch), 길이 무관 (N_SAMPLES 로 pad/truncate)
출력: (1, N_MELS, N_FRAMES) torch.float32  ← CNN 입력 (채널 1)
"""

from __future__ import annotations

import numpy as np
import torch

# ===== 잠긴 파라미터 (record_voice.py / train / infer 전부 동일해야 함) =====
SAMPLE_RATE = 16000
DURATION_S = 1.5
N_SAMPLES = int(SAMPLE_RATE * DURATION_S)        # 24000

N_FFT = 400                                       # 25 ms
WIN_LENGTH = 400
HOP_LENGTH = 160                                  # 10 ms
N_MELS = 64
F_MIN = 20.0
F_MAX = SAMPLE_RATE / 2.0                          # 8000

# torch.stft(center=True) 기준 프레임 수: 1 + N_SAMPLES // HOP
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH            # 151

_EPS = 1e-6


# ---- mel filterbank (HTK 공식) ----
def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(sample_rate=SAMPLE_RATE, n_fft=N_FFT,
                          n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX):
    """반환: (n_mels, n_fft//2 + 1) 삼각 필터 행렬."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0, sample_rate / 2.0, n_freqs)

    m_min, m_max = _hz_to_mel(f_min), _hz_to_mel(f_max)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz(m_pts)                       # (n_mels+2,)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = f_pts[m - 1], f_pts[m], f_pts[m + 1]
        # 상승부
        up = (fft_freqs - f_left) / max(f_center - f_left, 1e-9)
        # 하강부
        down = (f_right - fft_freqs) / max(f_right - f_center, 1e-9)
        fb[m - 1] = np.clip(np.minimum(up, down), 0.0, None)
    return torch.from_numpy(fb)


# 모듈 로드 시 1회 빌드 (CPU). device 는 추론 시 .to() 로 이동.
_MEL_FB = _build_mel_filterbank()
_WINDOW = torch.hann_window(WIN_LENGTH)


def _fix_length(audio: torch.Tensor, n=N_SAMPLES) -> torch.Tensor:
    """길이를 n 으로 맞춤 (짧으면 zero-pad, 길면 앞에서 truncate)."""
    L = audio.shape[-1]
    if L == n:
        return audio
    if L > n:
        return audio[..., :n]
    pad = n - L
    return torch.nn.functional.pad(audio, (0, pad))


def wav_to_logmel(audio, device=None, standardize=True) -> torch.Tensor:
    """16 kHz mono 파형 → (1, N_MELS, N_FRAMES) log-mel.

    audio: numpy.ndarray 또는 torch.Tensor, float32, [-1, 1] 권장.
    standardize: per-utterance (mean/std) 표준화 → 마이크 게인 차이에 강건.
    """
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio.astype(np.float32))
    audio = audio.float().flatten()
    if device is not None:
        audio = audio.to(device)

    audio = _fix_length(audio)

    mel_fb = _MEL_FB.to(audio.device)
    window = _WINDOW.to(audio.device)

    stft = torch.stft(
        audio, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
        window=window, center=True, pad_mode="reflect", return_complex=True,
    )
    power = stft.abs() ** 2                          # (n_freqs, frames)
    mel = mel_fb @ power                             # (n_mels, frames)
    logmel = torch.log(mel + _EPS)

    if standardize:
        logmel = (logmel - logmel.mean()) / (logmel.std() + _EPS)

    return logmel.unsqueeze(0)                       # (1, n_mels, frames)


def wav_to_logmel_seq(audio, device=None) -> torch.Tensor:
    """가변 길이 파형 → (N_MELS, T) raw log-mel (per-utterance 표준화 **없음**).

    스트리밍 추론/학습 합성용. 길이 고정도 하지 않는다(들어온 길이 그대로 T).
    정규화는 apply_cmvn 으로 **학습셋 고정 CMVN** 을 따로 적용한다
    (per-window 표준화는 무음 구간을 단위 분산으로 뻥튀기해 오발화를 유발하므로 금지).
    """
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio.astype(np.float32))
    audio = audio.float().flatten()
    if device is not None:
        audio = audio.to(device)

    mel_fb = _MEL_FB.to(audio.device)
    window = _WINDOW.to(audio.device)
    stft = torch.stft(
        audio, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
        window=window, center=True, pad_mode="reflect", return_complex=True,
    )
    power = stft.abs() ** 2                          # (n_freqs, T)
    mel = mel_fb @ power                             # (N_MELS, T)
    return torch.log(mel + _EPS)                     # (N_MELS, T)


def apply_cmvn(logmel: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """(N_MELS, T) log-mel 에 per-bin CMVN 적용. mean/std: (N_MELS,) 텐서.

    학습 시 1회 추정한 고정 통계를 학습/추론이 공유 → 무음 뻥튀기 아티팩트 제거.
    """
    mean = mean.to(logmel.device).view(-1, 1)
    std = std.to(logmel.device).view(-1, 1)
    return (logmel - mean) / (std + _EPS)


def rms(audio) -> float:
    """파형 RMS 에너지 (스트리밍 에너지 게이트용)."""
    if isinstance(audio, np.ndarray):
        return float(np.sqrt(np.mean(audio.astype(np.float32) ** 2) + 1e-12))
    return float(torch.sqrt(torch.mean(audio.float() ** 2) + 1e-12))


def load_wav(path) -> np.ndarray:
    """wav 파일 → 16 kHz mono float32 numpy (학습 시 사용).

    soundfile 로 읽고, 샘플레이트가 다르면 scipy 로 리샘플, mono 로 합침.
    """
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, sr)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return np.clip(audio, -1.0, 1.0)


if __name__ == "__main__":
    # 자가 점검: 더미 입력으로 shape 확인
    import sys
    dummy = np.random.randn(N_SAMPLES).astype(np.float32) * 0.05
    feat = wav_to_logmel(dummy)
    print(f"[audio_features] logmel shape = {tuple(feat.shape)} "
          f"(기대: (1, {N_MELS}, {N_FRAMES}))")
    print(f"  mel_fb = {tuple(_MEL_FB.shape)}, mean={feat.mean():.3f}, std={feat.std():.3f}")
    if len(sys.argv) > 1:
        w = load_wav(sys.argv[1])
        print(f"  load_wav({sys.argv[1]}): len={len(w)} ({len(w)/SAMPLE_RATE:.2f}s)")
        print(f"  → logmel {tuple(wav_to_logmel(w).shape)}")
