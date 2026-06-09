# `kws/` — ⚠️ LEGACY 통단어 KWS (clipping, Stage 0~9 ablation 발표용)

> **LEGACY 패키지입니다.** whole-clip(clipping) 분류기 — 실시간 배포에선
> train–serve 분포 불일치로 폐기됨. **발표용 ablation 자료로만 보존.**
>
> **실제 배포/시연 = streaming 방식:**
> - 런타임 코드: [`kws_stream/`](../kws_stream/) (StreamingKWS 검출기)
> - autodrive 통합 어댑터: [`perception/voice_detector_stream.py`](../perception/voice_detector_stream.py)
> - 가중치: [`weights/kws_stream_deploy.pth`](../weights/)
> - 학습/데이터 원본: `kws_jetson_deploy.zip` (repo 에선 삭제, zip 보관)
>
> 전환 배경: `notion_log_20260605.md` 참고.

기말 프로젝트의 **발표용 ablation 자료** 가 들어있는 옛 패키지.

## 역할

- **Stage 0~9 ablation** — Plain CNN → +momentum → +Adam → +BN → +WeightDecay → ...
  → +Augmentation → DSCNN → Final 9단계 학습 비교. 강의에서 배운 기법별 효과를
  통계적으로 입증.
- **5-fold cross-validation** (`train_kws_cv.py`) — 350샘플 환경에서 더 robust 평가.

## 파일

| 파일 | 역할 |
|---|---|
| `audio_features.py` | log-mel + **per-utterance 표준화** (옛 방식) |
| `model_kws.py` | `KWSModel` (Plain CNN / DSCNN, 1.5s softmax 7-way) |
| `train_kws.py` | Stage 별 학습 master (single split) |
| `train_kws_cv.py` | 5-fold CV 학습 + held-out test |
| `record_voice.py` | 1.5초 단어 녹음 도구 (legacy — 새 데이터는 deploy 권장) |
| `mic_test.py` | 학습된 통단어 모델 마이크 테스트 (push-to-record + stream) |
| `configs/stage*.json` | Stage 0~9 학습 config |
| `configs/labels.json` | 명령어 ↔ Sign 매핑 |
| `ablation/results_cv/` | Stage 별 학습 결과 JSON (loss/acc/confusion) |

## 학습된 모델

`../weights/` 에 위치:
- `kws_legacy_cv_final.pth` — 5-fold CV 최종 (CV val 0.916 ± 0.036, Test 0.922)
- `kws_legacy_stage7.pth` — Stage 7 (augmentation 적용)
- `kws_legacy_stage9.pth` — Stage 9 (전 기법 통합)

## 발표 활용 포인트

1. **점진적 개선 narrative**: baseline → Stage 9 정확도 곡선 (강의 기법 매핑)
2. **통계적 비교**: 5-fold CV mean ± std (단일 split 의 random 효과 제거)
3. **train/val/test 3-way split**: 편향 없는 최종 평가
4. **실시간 mismatch 발견**: 통단어 softmax + 슬라이딩 윈도우의 한계 → streaming 으로 전환 동기

## 한계 / 후속 작업

통단어 분류기를 슬라이딩 시키면 정렬 안 된 창이 대부분 → 실시간 정확도 폭락.
이 문제를 해결한 신규 streaming 검출기는 [`kws_jetson_deploy/`](../kws_jetson_deploy/)
(설계 노트 [CHANGES.md](../kws_jetson_deploy/CHANGES.md) 참조).
