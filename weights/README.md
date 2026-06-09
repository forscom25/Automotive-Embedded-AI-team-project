# `weights/` — 학습된 모델 가중치

## KWS 음성 인식

| 파일 | 용도 | 아키텍처 | 메타 |
|---|---|---|---|
| `kws_stream_deploy.pth` | **배포/시연** (autodrive 사용) | StreamingKWS (causal DS-TCN, 31.9K params) | val balanced-acc 99.7%, 오프라인 60/60, bg false positive 0 |
| `kws_legacy_cv_final.pth` | 발표용 (5-fold CV 최종) | KWSModel DSCNN (65KB) | CV val 0.916 ± 0.036, Test 0.922 |
| `kws_legacy_stage7.pth` | 발표용 (augmentation stage) | KWSModel Plain (384KB) | Stage 7 |
| `kws_legacy_stage9.pth` | 발표용 (전 기법 통합) | KWSModel (65KB) | Stage 9 |

**시연/배포는 `kws_stream_deploy.pth` 만 사용.** legacy 들은 발표 ablation
narrative 용 (강의 기법 → 정확도 개선 곡선).

전환은 [`control/configs/autodrive_with_manual.json`](../control/configs/autodrive_with_manual.json)
의 `kws_model_path` + `kws_model_type` 두 줄로:

```json
// 배포 (streaming, 추천)
"kws_model_path": "weights/kws_stream_deploy.pth",
"kws_model_type": "stream",

// 발표 데모 (legacy softmax)
"kws_model_path": "weights/kws_legacy_cv_final.pth",
"kws_model_type": "softmax",
```

## Path-following (도로 추종)

| 파일 | 메모 |
|---|---|
| `rover_model_trained_0522_ver3.pth` | 최종 path 모델 (val 0.0047, sens 0.397) |
| `rover_model_trained_0522_ver3.engine` | TensorRT 변환본 (FP16) |
| `rover_model_trained_0522_ver3.onnx` | ONNX (export 중간) |
| `road_following_*` | 옛 path 모델들 (참조용) |
| `path_model_simple.*` | 비교 실험본 |

## YOLO (표지판/신호등) — Legacy

| 파일 | 메모 |
|---|---|
| `best.engine` | TensorRT engine (배포) |
| `best.onnx` | ONNX |

KWS 로 대체했으나 (기말 프로젝트 결정) hybrid 모드 / 발표 비교용으로 보존.

## 명명 규칙

- `kws_stream_*` : 신규 streaming 검출기
- `kws_legacy_*` : 옛 통단어 softmax (Stage 0~9 ablation)
- `rover_model_*` : path-following CNN
- `*.pth` : PyTorch state_dict 체크포인트
- `*.engine` : TensorRT FP16 엔진 (배포용)
- `*.onnx` : ONNX 중간 형식 (export 단계)
