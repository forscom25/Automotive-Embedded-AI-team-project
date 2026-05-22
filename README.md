# Automotive Embedded AI — Team Project

한양대학교 ECL3003 임베디드 AI 팀 프로젝트.
Jetson Orin Nano 기반 자율주행 로버로 4개 트랙 task 를 수행한다.

## 트랙 Task (각 5점, 총 20점)

| Task | 내용 | 인지 방식 |
|---|---|---|
| 1 | 회전교차로 좌/우 진출 | YOLO (`turn_left`, `turn_right` 표지판) |
| 2 | 표지판 정지 / 보행자 서행 | YOLO (`stop`, `pedestrian`) |
| 3 | 신호등 빨강/녹색 | YOLO (`traffic` 단일 클래스) + HSV 색 판별 |
| 4 | 회전교차로 NPC 차량 회피 | YOLO (`car`) |

도로 추종은 5점 path-following 모델 (ResNet18 dual-camera + intent L/S/R) 로 처리.

## 디렉토리 구조

```
project/
├── perception/      인지 모듈 (FSM, YOLO+HSV sign 검출, HSV 튜닝)
├── models/          PyTorch nn.Module 정의 (5점 path 모델)
│   └── legacy/       구 1점 회귀 모델 (보존용)
├── training/        모델 학습 + history 시각화
│   └── legacy/       구 모델 학습 스크립트
├── control/         자율/수동 주행 (state machine 통합, P 컨트롤러)
│   ├── steer_math.py   순수 조향 수식 (단위 테스트 가능)
│   └── legacy/         구 1점 모델용 주행 스크립트
├── labeling/        라벨링 도구 + 데이터 수집/추출/업로드
├── debug/           단위 테스트 + YOLO/path 추론 시각화
│   └── legacy/       구 모델 추론 검증
├── dataset/
│   └── annotations/  hand-labeled path 라벨 (.txt, intent 별)
└── weights/         학습 history(.json) + plot(.png) 만 commit
```

## 주요 실행 파일

```bash
# 자율 주행 (path-following + FSM + 웹 시각화)
python3 control/autodrive_road_following_dual_web.py

# 수동 주행 + 모델 예측 오버레이 (운전하며 모델 검증)
python3 control/drive_road_following_dual_web.py

# 라벨링 (5점 path + intent)
python3 labeling/label_web.py
python3 labeling/label_web_main.py        # 메인 owner 용
python3 "labeling/label_web DG.py"        # 팀원별 변종
python3 "labeling/label_web SB.py"

# 학습
python3 training/train_path_dual_resnet.py

# 디버그
python3 debug/test_state_kbd.py              # 키보드 주행 + FSM 검증
python3 debug/test_state_kbd.py --no-motor   # 모터 비활성, FSM 전이만
python3 debug/test_sign_yolo_live.py         # YOLO 표지판 실시간 테스트
python3 debug/debug_wheel_stall.py           # 휠 stall 임계 측정
```

## Git 에 포함되지 않는 것

용량이 큰 ML 산출물과 원본 데이터는 `.gitignore` 로 제외, 별도 백업.

- `weights/*.pth`, `*.pt`, `*.engine` — 학습된 모델 가중치
- `models_v1/` — 구 모델 + ONNX/TRT
- `dataset/images*/`, `dataset/videos/` — 원본 이미지/영상
- `logs/` — 업로드 체크포인트 등 자동 생성

`dataset/annotations/` 의 라벨 텍스트는 commit 됨 (hand-labeled, 재생성 불가).

## 하드웨어

- Jetson Orin Nano
- CSI 카메라 2 대 (cam0 우, cam1 좌)
- WaveShare General Driver Board (시리얼 `/dev/ttyUSB0`, 115200 baud, `{"T":1,"L":..,"R":..}` 프로토콜)
