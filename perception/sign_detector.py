"""
표지판 인지 모듈.

카메라 BGR 프레임 → YOLO 추론 → (Sign, conf, bboxes) 산출.

이 파일은 perception (인지) 전용. 상태 전이/제어는 drive_state_machine.py
및 호출자가 담당.

YOLO 클래스 (best.pt): car, pedestrian, stop, traffic, turn_left, turn_right
  - 'traffic' 은 위치만 검출하고 HSV 후처리로 RED/GREEN 분리.
  - 'car' 는 Sign 으로 다루지 않음. SignDetector 가 NPC bbox/area_ratio 를
    별도 채널로 노출 (last_npc_bbox, last_npc_area_ratio).
  - 표지판은 클래스별 area_ratio 임계값 (configs/sign_detector.json) 통과 시에만
    confirmed 로 격상. 트랙에서 measure_sign_area.py 로 측정한 값.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple


# ============================================================
# 1. Sign enum — 인지 결과 카테고리
# ============================================================

class Sign(Enum):
    NONE = auto()
    TURN_LEFT = auto()
    TURN_RIGHT = auto()
    STOP = auto()
    PEDESTRIAN = auto()
    TRAFFIC_RED = auto()
    TRAFFIC_GREEN = auto()
    NPC_VEHICLE = auto()   # 호환용. 신규 코드는 npc_bbox/npc_area_ratio 채널 사용.


# YOLO 클래스 이름 → Sign 매핑.
# 'traffic' 은 HSV 분기, 'car' 는 NPC 채널 (Sign 매핑 X).
_YOLO_NAME_TO_SIGN = {
    "turn_left":  Sign.TURN_LEFT,
    "turn_right": Sign.TURN_RIGHT,
    "stop":       Sign.STOP,
    "pedestrian": Sign.PEDESTRIAN,
}


# In-code 기본값 — configs/sign_detector.json 미존재/파싱실패 시 fallback.
# 실측치는 JSON 에 두고, 여기는 안전한 baseline.
_DEFAULTS = {
    "yolo": {"conf": 0.4, "iou": 0.5, "imgsz": 640},
    "sticky_frames": 2,
    "abs_min_area_px": 100.0,
    "area_ratio_min": {
        "turn_left":  0.0043,
        "turn_right": 0.0043,
        "stop":       0.020,
        "pedestrian": 0.015,
        "traffic":    0.003,
        "car":        0.002,   # NPC — 멀리서도 잡힘 (yield 후 peak detection 으로 release)
    },
}

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "configs", "sign_detector.json"
)


def _strip_meta(d):
    """JSON 의 '_comment' 같은 메타 키 제거 (재귀)."""
    if isinstance(d, dict):
        return {k: _strip_meta(v) for k, v in d.items() if not k.startswith("_")}
    return d


def load_config(json_path: Optional[str] = None) -> Dict:
    """configs/sign_detector.json 로드 → _DEFAULTS 와 shallow merge.

    파일 없거나 파싱 실패 시 _DEFAULTS 복사본 리턴 (모듈 동작은 유지).
    """
    path = json_path or DEFAULT_CONFIG_PATH
    cfg: Dict = {
        "yolo": dict(_DEFAULTS["yolo"]),
        "sticky_frames": _DEFAULTS["sticky_frames"],
        "abs_min_area_px": _DEFAULTS["abs_min_area_px"],
        "area_ratio_min": dict(_DEFAULTS["area_ratio_min"]),
    }
    if not os.path.exists(path):
        return cfg
    try:
        with open(path) as f:
            raw = _strip_meta(json.load(f))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[sign_detector] config JSON 로드 실패 ({path}): {e}")
        return cfg
    if "yolo" in raw and isinstance(raw["yolo"], dict):
        cfg["yolo"].update(raw["yolo"])
    if "sticky_frames" in raw:
        cfg["sticky_frames"] = int(raw["sticky_frames"])
    if "abs_min_area_px" in raw:
        cfg["abs_min_area_px"] = float(raw["abs_min_area_px"])
    if "area_ratio_min" in raw and isinstance(raw["area_ratio_min"], dict):
        for k, v in raw["area_ratio_min"].items():
            if isinstance(v, (int, float)):
                cfg["area_ratio_min"][k] = float(v)
    return cfg


# ============================================================
# 2. Detection — 1프레임 raw 결과 (디버깅/시각화용)
# ============================================================

@dataclass
class Detection:
    sign: Sign
    conf: float
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    area_ratio: float                          # 박스면적 / 프레임면적
    raw_class: str
    traffic_color: Optional[str] = None        # "red"|"green"|"unknown"|None
    passed_size_gate: bool = False             # 클래스별 min_area_ratio 통과 여부


# ============================================================
# 3. SignDetector — YOLO + HSV + size 게이팅 + sticky 필터
# ============================================================

class SignDetector:
    """카메라 프레임 → (Sign, conf). YOLO + HSV + size 게이팅 + sticky.

    size 게이팅: 박스 area_ratio 가 클래스별 `min_area_ratio` 이상이어야 격상.
                 멀리서 잡힌 작은 박스는 자동 무시.
    sticky: 같은 sign 이 N 프레임 연속 잡혀야 confirmed (false positive 방어).

    NPC ("car") 는 Sign 으로 격상 X. detect() 후:
        det.last_npc_bbox        : NPC 박스 (가장 큰 거 1개) 또는 None
        det.last_npc_area_ratio  : NPC area_ratio (없으면 0.0)
    호출자가 이걸 Perception.npc_area_ratio 에 넣어서 FSM 에 전달.

    사용 (간단형 — configs/sign_detector.json 자동 로드):
        det = SignDetector("weights/best.engine")
        sign, conf = det.detect(cam0_bgr, cam1_bgr)
        fsm.tick(Perception(
            detected_sign=sign, sign_confidence=conf,
            sign_area_ratio=det.last_sign_area_ratio,
            npc_area_ratio=det.last_npc_area_ratio,
            npc_bbox=det.last_npc_bbox,
        ))

    weights=None 으로 생성하면 stub 모드 (항상 Sign.NONE).
    개별 인자 (conf/iou/imgsz/sticky_frames/abs_min_area_px/min_area_ratio) 를
    명시하면 JSON 값을 덮어쓴다.
    """

    def __init__(self,
                 weights: Optional[str] = None,
                 conf: Optional[float] = None,
                 iou: Optional[float] = None,
                 imgsz: Optional[int] = None,
                 sticky_frames: Optional[int] = None,
                 min_area_ratio: Optional[Dict[str, float]] = None,
                 abs_min_area_px: Optional[float] = None,
                 config_path: Optional[str] = None):
        """JSON 기본값 + 명시된 인자 override.

        config_path: configs/sign_detector.json 외 다른 파일 사용 시 지정.
        min_area_ratio: 클래스별 area_ratio 임계값 추가 override (누락된 키는 JSON 값 유지).
        """
        cfg = load_config(config_path)
        self.conf = float(conf) if conf is not None else float(cfg["yolo"]["conf"])
        self.iou = float(iou) if iou is not None else float(cfg["yolo"]["iou"])
        self.imgsz = int(imgsz) if imgsz is not None else int(cfg["yolo"]["imgsz"])
        sf = int(sticky_frames) if sticky_frames is not None else int(cfg["sticky_frames"])
        self.sticky_frames = max(1, sf)
        self.abs_min_area_px = (
            float(abs_min_area_px) if abs_min_area_px is not None
            else float(cfg["abs_min_area_px"])
        )
        self.min_area_ratio: Dict[str, float] = dict(cfg["area_ratio_min"])
        if min_area_ratio:
            self.min_area_ratio.update(min_area_ratio)
        self._sticky_sign = Sign.NONE
        self._sticky_count = 0
        self.last_detections: List[Detection] = []
        self.last_sign_area_ratio: float = 0.0
        self.last_sign_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_npc_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_npc_area_ratio: float = 0.0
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
        """1프레임 YOLO + HSV. area_ratio + size 게이트 기록, sticky 적용 전."""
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

        h, w = bgr.shape[:2]
        frame_area = float(max(1, h * w))
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            area_px = (x2 - x1) * (y2 - y1)
            if area_px < self.abs_min_area_px:
                continue
            area_ratio = float(area_px) / frame_area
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
                    sign = Sign.NONE
            elif name == "car":
                sign = Sign.NONE   # NPC 는 Sign 격상 X
            else:
                sign = _YOLO_NAME_TO_SIGN.get(name, Sign.NONE)

            threshold = self.min_area_ratio.get(name, 0.0)
            passed_gate = area_ratio >= threshold

            out.append(Detection(
                sign=sign,
                conf=float(c),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                area_ratio=area_ratio,
                raw_class=name,
                traffic_color=traffic_color,
                passed_size_gate=passed_gate,
            ))
        return out

    def detect(self, cam0_bgr, cam1_bgr=None) -> Tuple[Sign, float]:
        """프레임 → (Sign, conf). size gate + sticky 통과만 격상.

        부수효과로 다음 속성 업데이트:
          self.last_sign_area_ratio  — confirmed sign 박스의 area_ratio
          self.last_npc_bbox         — NPC 박스 (size gate 통과한 가장 큰 거)
          self.last_npc_area_ratio   — NPC area_ratio (없으면 0)
        """
        detections = self._raw_detect(cam0_bgr)
        self.last_detections = detections

        # ---- NPC 채널 (car 클래스, size gate 통과한 것 중 가장 큰 박스)
        npc_max_area = 0.0
        npc_max_bbox = None
        for d in detections:
            if d.raw_class != "car" or not d.passed_size_gate:
                continue
            if d.area_ratio > npc_max_area:
                npc_max_area = d.area_ratio
                npc_max_bbox = d.bbox
        self.last_npc_area_ratio = npc_max_area
        self.last_npc_bbox = npc_max_bbox

        # ---- Sign 채널 (size gate + 의미있는 sign 중 최고 conf)
        top_sign = Sign.NONE
        top_conf = 0.0
        top_area = 0.0
        top_bbox: Optional[Tuple[float, float, float, float]] = None
        for d in detections:
            if d.sign == Sign.NONE or not d.passed_size_gate:
                continue
            if d.conf > top_conf:
                top_sign = d.sign
                top_conf = d.conf
                top_area = d.area_ratio
                top_bbox = d.bbox

        # ---- sticky 필터
        if top_sign == self._sticky_sign:
            self._sticky_count += 1
        else:
            self._sticky_sign = top_sign
            self._sticky_count = 1

        if self._sticky_count >= self.sticky_frames and top_sign != Sign.NONE:
            self.last_sign_area_ratio = top_area
            self.last_sign_bbox = top_bbox
            return top_sign, top_conf
        self.last_sign_area_ratio = 0.0
        self.last_sign_bbox = None
        return Sign.NONE, 0.0
