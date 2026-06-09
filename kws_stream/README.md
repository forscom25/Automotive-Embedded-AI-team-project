# `kws_stream/` — Streaming KWS 런타임 패키지 (배포/시연용)

streaming KWS 검출기(`StreamingKWS`, causal DS-TCN)의 **추론 런타임 코드**.
autodrive 가 음성 명령 인식에 실제로 사용하는 in-repo source 패키지.

> 원본은 `kws_jetson_deploy/`(학습 스크립트 + 데이터 포함) 였으나 **repo 에선 삭제,
> `kws_jetson_deploy.zip` 으로 보관**. 데이터/가중치는 아래처럼 repo 안으로 옮겨짐.
> 이 폴더가 런타임 코드의 진실의 원천이다.

## 왜 `kws/` 와 따로 존재?

`kws/`(legacy clipping) 와 streaming 코드가 **같은 모듈 이름 `kws`** 라 sys.path 에
둘 다 올리면 import 충돌. 그래서 streaming 코드는 별도 네임스페이스 `kws_stream` 으로
둔다(내부 import 도 `from kws_stream.X`). 어댑터
[perception/voice_detector_stream.py](../perception/voice_detector_stream.py) 가 이 패키지를 import.

## 구성

### 코드 (이 폴더)
| 파일 | 역할 |
|---|---|
| `audio_features.py` | log-mel + **고정 CMVN** (학습/추론 공유) |
| `model_kws.py` | `StreamingKWS`(causal DS-TCN) + `KWSModel`(옛) |
| `voice_detector.py` | `StreamingKWSDetector` (envelope + threshold 검출) |
| `configs/labels.json` | 명령어 ↔ Sign 매핑 |
| `configs/thresholds.json` | 클래스별 발화 임계 (⚠️ standalone CLI 에서만 자동 로드 — autodrive 어댑터 경로는 미반영) |
| `configs/stream.json` | 학습 hyperparameter (train_stream.py 용, 참조) |

### 런타임 자산 (이 폴더 밖, repo 안)
| 위치 | 내용 |
|---|---|
| [`../weights/kws_stream_deploy.pth`](../weights/) | 배포 가중치 (`StreamingKWSDetector` 가 로드) |
| [`../dataset/voice/`](../dataset/) `, /noise/, /voice_bad/` | 데이터셋 (green·pedestrian +40 보강본, 불량 23 격리) |
| [`../perception/voice_detector_stream.py`](../perception/voice_detector_stream.py) | autodrive 통합 어댑터 (SignDetector drop-in) |

## 실행 (standalone 테스트)
```bash
cd ~/HYU-ECL3003/rover/project
python3 -m kws_stream.voice_detector --weights weights/kws_stream_deploy.pth \
    --debug --audio-device 0
# wav 파일로 검증(마이크 없이): --simulate test.wav
```

## ⚠️ 학습/재학습 코드는 repo 에 없음 (zip 보관)

streaming 학습/수집 스크립트는 `kws_jetson_deploy.zip` 에만 있다:
`train_stream.py`, `check_clips.py`, `record_noise.py`.
재학습 / ③ 하이브리드 ablation 시 unzip 후 deploy 안에서 실행:
```bash
# (kws_jetson_deploy.zip unzip 후, 그 폴더 안에서)
python3 -m kws.train_stream --config kws/configs/stream.json
```
> 데이터는 이미 repo `../dataset/` 에 있으므로, 학습 시 deploy 의 데이터 경로를
> repo dataset 으로 맞추거나 dataset 을 deploy 안으로 심볼릭/복사.

### 코드만 동기화 (zip 갱신 시)
```bash
cd ~/HYU-ECL3003/rover/project
# (kws_jetson_deploy 를 임시 unzip 한 상태에서)
cp kws_jetson_deploy/kws/{__init__,audio_features,model_kws,voice_detector}.py kws_stream/
cp kws_jetson_deploy/kws/configs/{labels,thresholds,stream}.json kws_stream/configs/
for f in kws_stream/*.py; do
  sed -i 's|from kws\.|from kws_stream.|g; s|import kws\.|import kws_stream.|g' "$f"
done
# voice_detector.py 의 DEFAULT_WEIGHTS 는 weights/kws_stream_deploy.pth 로 유지
```

## 동작 진실의 원천
- **런타임 코드**: 이 폴더 `kws_stream/`
- **모델 정의 / 학습 로직**: `kws_jetson_deploy.zip` (`train_stream.py`)
- **autodrive 어댑터**: [`../perception/voice_detector_stream.py`](../perception/voice_detector_stream.py)
- **가중치**: [`../weights/kws_stream_deploy.pth`](../weights/)
- **데이터**: [`../dataset/`](../dataset/)
- **전환 배경**: `notion_log_20260605.md`
