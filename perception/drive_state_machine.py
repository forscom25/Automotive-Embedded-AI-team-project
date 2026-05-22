"""
주행 상태머신.

카메라 프레임 → (YOLO + HSV) → Sign 검출 → state 전이.

이 파일은 perception + state 판단 전용. 휠 명령/serial 송신/도로 추종 같은
제어 로직은 호출자 (drive_road_following_dual.py,
autodrive_road_following_dual_web.py, test_state_kbd.py 등) 가 담당.

Task 매핑 (Track_Announcement.pdf):
  Task1  회전교차로 좌/우    -> Sign.TURN_LEFT / TURN_RIGHT
  Task2  표지판 정지/보행자   -> Sign.STOP / PEDESTRIAN
  Task3  신호등              -> Sign.TRAFFIC_RED / TRAFFIC_GREEN
                                (YOLO 'traffic' 단일 클래스 + HSV 후처리)
  Task4  회전교차로 회피      -> Sign.NPC_VEHICLE

YOLO 클래스 (best.pt): car, pedestrian, stop, traffic, turn_left, turn_right
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple


# ============================================================
# 1. enum
# ============================================================

class Sign(Enum):
    NONE = auto()
    TURN_LEFT = auto()
    TURN_RIGHT = auto()
    STOP = auto()
    PEDESTRIAN = auto()
    TRAFFIC_RED = auto()
    TRAFFIC_GREEN = auto()
    NPC_VEHICLE = auto()


class DriveState(Enum):
    LANE_FOLLOWING = auto()       # 기본 도로 추종
    SLOW_FOLLOWING = auto()       # 보행자 서행
    STOP_WAIT = auto()            # STOP 표지판: 시간 만료 후 출발
    RED_WAIT = auto()             # 적색 신호: 녹색 봐야만 출발 (timeout 없음)
    ROUNDABOUT_RIGHT = auto()     # 회전교차로 우측 즉시 출구
    ROUNDABOUT_LEFT = auto()      # 회전교차로 반시계 ~270°
    AVOID_NPC = auto()            # NPC 회피 (정지 대기)


# ============================================================
# 2. 인지 결과
# ============================================================

@dataclass
class Perception:
    cam0_x: float = 0.0
    cam0_y: float = 0.0
    cam1_x: float = 0.0
    cam1_y: float = 0.0
    image_width: int = 640
    image_height: int = 360
    detected_sign: Sign = Sign.NONE
    sign_confidence: float = 0.0


# ============================================================
# 3. Sign Detector (YOLO + HSV + sticky 필터)
# ============================================================

# YOLO best.pt 클래스 이름 → Sign 매핑.
# 'traffic' 은 위치만 검출하고 HSV 후처리로 RED/GREEN 분리.
_YOLO_NAME_TO_SIGN = {
    "turn_left":  Sign.TURN_LEFT,
    "turn_right": Sign.TURN_RIGHT,
    "stop":       Sign.STOP,
    "pedestrian": Sign.PEDESTRIAN,
    "car":        Sign.NPC_VEHICLE,
    # "traffic" 은 SignDetector 내부에서 별도 분기
}


@dataclass
class Detection:
    """1프레임 detection 결과 (시각화/디버깅용)."""
    sign: Sign
    conf: float
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    raw_class: str
    traffic_color: Optional[str] = None        # "red"|"green"|"unknown"|None


class SignDetector:
    """카메라 프레임 → (Sign, conf). YOLO + HSV + sticky 필터.

    sticky: 같은 sign 이 N 프레임 연속 잡혀야 confirmed (false positive 방어).
            특히 ROUNDABOUT / AVOID_NPC 처럼 비가역 동작 trigger 보호.

    사용:
        det = SignDetector("project/best.pt", conf=0.4, sticky_frames=2)
        sign, conf = det.detect(cam0_bgr, cam1_bgr)
        # 시각화/디버깅:
        for d in det.last_detections:
            ...

    weights=None 으로 생성하면 stub 모드 (항상 Sign.NONE) — 기존 호출자
    호환용. YOLO 가중치 경로 넘기면 실제 검출 활성화.
    """

    def __init__(self,
                 weights: Optional[str] = None,
                 conf: float = 0.4,
                 iou: float = 0.35,
                 imgsz: int = 640,
                 sticky_frames: int = 2,
                 min_area: float = 200.0):
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.sticky_frames = max(1, sticky_frames)
        self.min_area = min_area
        self._sticky_sign = Sign.NONE
        self._sticky_count = 0
        self.last_detections: List[Detection] = []
        self._model = None
        self._names = None
        if weights is not None:
            from ultralytics import YOLO
            self._model = YOLO(weights)
            self._names = self._model.names

    @property
    def class_names(self):
        return self._names

    def _raw_detect(self, bgr) -> List[Detection]:
        """1프레임 YOLO + HSV. sticky 필터 적용 전."""
        if self._model is None or bgr is None:
            return []
        results = self._model.predict(
            bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            verbose=False,
        )
        boxes = results[0].boxes
        out: List[Detection] = []
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            area = (x2 - x1) * (y2 - y1)
            if area < self.min_area:
                continue
            name = self._names.get(int(k), str(k))
            traffic_color = None
            if name == "traffic":
                from perception.traffic_light_hsv import classify_bbox
                tc = classify_bbox(bgr, (x1, y1, x2, y2))
                traffic_color = tc.color
                if tc.is_red:
                    sign = Sign.TRAFFIC_RED
                elif tc.is_green:
                    sign = Sign.TRAFFIC_GREEN
                else:
                    sign = Sign.NONE   # color unknown → 확실하지 않으면 무시
            else:
                sign = _YOLO_NAME_TO_SIGN.get(name, Sign.NONE)
            out.append(Detection(
                sign=sign,
                conf=float(c),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                raw_class=name,
                traffic_color=traffic_color,
            ))
        return out

    def detect(self, cam0_bgr, cam1_bgr=None) -> Tuple[Sign, float]:
        """프레임 → (Sign, conf). sticky 필터 적용 결과."""
        detections = self._raw_detect(cam0_bgr)
        self.last_detections = detections

        # 최고 conf 의 의미있는 sign 선택
        top_sign = Sign.NONE
        top_conf = 0.0
        for d in detections:
            if d.sign == Sign.NONE:
                continue
            if d.conf > top_conf:
                top_sign = d.sign
                top_conf = d.conf

        # sticky 필터 — 같은 sign 이 N 프레임 연속
        if top_sign == self._sticky_sign:
            self._sticky_count += 1
        else:
            self._sticky_sign = top_sign
            self._sticky_count = 1

        if self._sticky_count >= self.sticky_frames and top_sign != Sign.NONE:
            return top_sign, top_conf
        return Sign.NONE, 0.0


# ============================================================
# 4. 상태머신 — 상태 판단 전용
# ============================================================

class DriveStateMachine:
    """Sign + 시간 → DriveState 전이. 실제 제어는 호출자가."""

    # 시간 상수 (트랙에서 측정 후 튜닝)
    STOP_DURATION_S = 2.0          # STOP 표지판 정지 시간
    SLOW_DURATION_S = 4.0          # 보행자 서행 유지
    ROUNDABOUT_RIGHT_T = 1.8       # 우측 출구까지 open-loop 시간
    ROUNDABOUT_LEFT_T = 5.5        # 반시계 270° open-loop 시간
    AVOID_WAIT_T = 3.0             # NPC 지나갈 대기

    def __init__(self, log: bool = True):
        self.state = DriveState.LANE_FOLLOWING
        self.state_entered_t = time.monotonic()
        self.log = log

    def _enter(self, new_state: DriveState):
        if new_state == self.state:
            return
        if self.log:
            print(f"[FSM] {self.state.name} -> {new_state.name}")
        self.state = new_state
        self.state_entered_t = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.state_entered_t

    def _maybe_transition(self, p: Perception):
        sign = p.detected_sign
        st = self.state

        # 도로 추종 / 서행 중 — sign 으로 분기 가능
        if st in (DriveState.LANE_FOLLOWING, DriveState.SLOW_FOLLOWING):
            if sign == Sign.STOP:
                self._enter(DriveState.STOP_WAIT)
            elif sign == Sign.TRAFFIC_RED:
                self._enter(DriveState.RED_WAIT)
            elif sign == Sign.PEDESTRIAN:
                self._enter(DriveState.SLOW_FOLLOWING)
            elif sign == Sign.TURN_RIGHT:
                self._enter(DriveState.ROUNDABOUT_RIGHT)
            elif sign == Sign.TURN_LEFT:
                self._enter(DriveState.ROUNDABOUT_LEFT)
            elif sign == Sign.NPC_VEHICLE:
                self._enter(DriveState.AVOID_NPC)
            elif (st == DriveState.SLOW_FOLLOWING
                  and self.elapsed >= self.SLOW_DURATION_S):
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # STOP 표지판: 시간 만료로 출발 (sign 변화 무시)
        if st == DriveState.STOP_WAIT:
            if self.elapsed >= self.STOP_DURATION_S:
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # 적색 신호: 녹색 봐야만 출발. timeout 없음 — RED 가 잠깐 끊겨도 안전.
        if st == DriveState.RED_WAIT:
            if sign == Sign.TRAFFIC_GREEN:
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # 회전교차로 open-loop 시간 종료
        if st == DriveState.ROUNDABOUT_RIGHT:
            if self.elapsed >= self.ROUNDABOUT_RIGHT_T:
                self._enter(DriveState.LANE_FOLLOWING)
            return

        if st == DriveState.ROUNDABOUT_LEFT:
            if self.elapsed >= self.ROUNDABOUT_LEFT_T:
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # NPC 회피: 일정 시간 대기
        if st == DriveState.AVOID_NPC:
            if self.elapsed >= self.AVOID_WAIT_T:
                self._enter(DriveState.LANE_FOLLOWING)
            return

    def tick(self, p: Perception) -> DriveState:
        """Perception 받아 상태 전이 후 현재 state 반환."""
        self._maybe_transition(p)
        return self.state


# ============================================================
# 5. State → (CNN intent, speed_factor) — 호출자 편의 매핑
# ============================================================

def state_to_intent_speed(state: DriveState) -> Tuple[str, float]:
    """DriveState → (intent ∈ {L,S,R}, speed_factor ∈ [0,1]).

    intent: CNN path 모델 분기 입력.
    speed_factor: CRUISE_SPEED 에 곱할 배율. 0=정지, 1=cruise, 0.5=서행.

    실제 휠 명령/serial 송신은 호출자가 이 값을 받아 처리.
    """
    if state == DriveState.LANE_FOLLOWING:
        return ("S", 1.0)
    if state == DriveState.SLOW_FOLLOWING:
        return ("S", 0.5)
    if state == DriveState.STOP_WAIT:
        return ("S", 0.0)
    if state == DriveState.RED_WAIT:
        return ("S", 0.0)
    if state == DriveState.ROUNDABOUT_RIGHT:
        return ("R", 1.0)
    if state == DriveState.ROUNDABOUT_LEFT:
        return ("L", 1.0)
    if state == DriveState.AVOID_NPC:
        return ("S", 0.0)
    return ("S", 1.0)
