"""
신호등 색상 분류 (HSV).

YOLO 를 "traffic" 단일 클래스로 학습해 위치만 검출하고, 이 함수가 bbox 안
픽셀의 HSV 분포로 적/녹 을 판별한다. (red/green 두 클래스로 분리 학습이
잘 안돼서 클래스 통합 후 후처리로 색 판별)

OpenCV HSV 범위:
  H: 0..179, S: 0..255, V: 0..255
  - 빨강: H ∈ [0..10] ∪ [160..179] (Hue 가 wrap-around)
  - 녹색: H ∈ [40..85]

트랙의 실제 LED 발광 색에 맞춰 RED_RANGES / GREEN_RANGE / MIN_PIXEL_RATIO 를
조정하면 정확도가 올라간다. 디버깅용으로 inspect_patch() 가 마스크 비율을
같이 반환한다.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


# ============================================================
# Config loader
# ============================================================
# HSV 임계값은 configs/traffic_light_hsv.json 에서 로드.
# tune_traffic_hsv.py 로 측정 후 JSON 수정.

_DEFAULTS = {
    # (low_h, low_s, low_v), (high_h, high_s, high_v)
    "red_ranges": (((75, 0, 122), (128, 255, 255)),),
    "green_range": ((40, 60, 60), (90, 255, 255)),
    "min_pixel_ratio": 0.02,
    "dominance_ratio": 1.5,
    # 녹색이 이 비율 이상이면 빨강 무시하고 green 으로 결정.
    # 신호등 하우징의 빨강이 가까이서 dominance 를 깨는 문제 방지.
    # 0 으로 두면 우선순위 비활성.
    "green_priority_ratio": 0.03,
}

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "configs", "traffic_light_hsv.json"
)


def _to_range_tuple(r) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    lo, hi = r
    return (tuple(int(x) for x in lo), tuple(int(x) for x in hi))


def load_config(json_path: Optional[str] = None) -> dict:
    """configs/traffic_light_hsv.json 로드 → _DEFAULTS 와 merge."""
    path = json_path or DEFAULT_CONFIG_PATH
    cfg = {
        "red_ranges": tuple(_DEFAULTS["red_ranges"]),
        "green_range": _DEFAULTS["green_range"],
        "min_pixel_ratio": _DEFAULTS["min_pixel_ratio"],
        "dominance_ratio": _DEFAULTS["dominance_ratio"],
        "green_priority_ratio": _DEFAULTS["green_priority_ratio"],
    }
    if not os.path.exists(path):
        return cfg
    try:
        with open(path) as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[traffic_light_hsv] config JSON 로드 실패 ({path}): {e}")
        return cfg
    if "red_ranges" in raw and isinstance(raw["red_ranges"], list):
        cfg["red_ranges"] = tuple(_to_range_tuple(r) for r in raw["red_ranges"])
    if "green_range" in raw:
        cfg["green_range"] = _to_range_tuple(raw["green_range"])
    if "min_pixel_ratio" in raw:
        cfg["min_pixel_ratio"] = float(raw["min_pixel_ratio"])
    if "dominance_ratio" in raw:
        cfg["dominance_ratio"] = float(raw["dominance_ratio"])
    if "green_priority_ratio" in raw:
        cfg["green_priority_ratio"] = float(raw["green_priority_ratio"])
    return cfg


# 모듈 import 시점에 JSON 로드. 런타임 갱신은 set_config() 로.
_cfg = load_config()
RED_RANGES = _cfg["red_ranges"]
GREEN_RANGE = _cfg["green_range"]
MIN_PIXEL_RATIO = _cfg["min_pixel_ratio"]
DOMINANCE_RATIO = _cfg["dominance_ratio"]
GREEN_PRIORITY_RATIO = _cfg["green_priority_ratio"]


def set_config(json_path: Optional[str] = None) -> None:
    """런타임에 JSON 다시 읽어 모듈 globals 갱신 (트랙 도중 튜닝용)."""
    global RED_RANGES, GREEN_RANGE, MIN_PIXEL_RATIO, DOMINANCE_RATIO
    global GREEN_PRIORITY_RATIO
    c = load_config(json_path)
    RED_RANGES = c["red_ranges"]
    GREEN_RANGE = c["green_range"]
    MIN_PIXEL_RATIO = c["min_pixel_ratio"]
    DOMINANCE_RATIO = c["dominance_ratio"]
    GREEN_PRIORITY_RATIO = c["green_priority_ratio"]


@dataclass
class TrafficColor:
    color: str          # "red" | "green" | "unknown"
    red_ratio: float    # 박스 안 빨강 픽셀 비율 (0..1)
    green_ratio: float  # 박스 안 초록 픽셀 비율 (0..1)

    @property
    def is_red(self) -> bool:
        return self.color == "red"

    @property
    def is_green(self) -> bool:
        return self.color == "green"


def _red_mask(hsv: np.ndarray) -> np.ndarray:
    h, w = hsv.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for lo, hi in RED_RANGES:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return mask


def _green_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(
        hsv,
        np.array(GREEN_RANGE[0], np.uint8),
        np.array(GREEN_RANGE[1], np.uint8),
    )


def _decide_color(red_n: int, green_n: int, red_r: float, green_r: float) -> str:
    if red_r < MIN_PIXEL_RATIO and green_r < MIN_PIXEL_RATIO:
        return "unknown"
    # 신호등 하우징의 빨강이 가까이서 면적을 키워도, 녹색 LED 가 점등돼
    # 일정 비율 이상 보이면 빨강은 꺼진 상태이므로 무조건 green.
    if GREEN_PRIORITY_RATIO > 0 and green_r >= GREEN_PRIORITY_RATIO:
        return "green"
    if red_n >= DOMINANCE_RATIO * max(1, green_n):
        return "red"
    if green_n >= DOMINANCE_RATIO * max(1, red_n):
        return "green"
    return "unknown"


def classify_patch(bgr_patch: np.ndarray) -> TrafficColor:
    """bbox 안의 BGR 패치 → 색상.

    적/녹 마스크 픽셀 수를 세서 비율 + 우세 비교로 판별.
    """
    if bgr_patch is None or bgr_patch.size == 0:
        return TrafficColor("unknown", 0.0, 0.0)

    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    total = max(1, h * w)

    red_n = int(cv2.countNonZero(_red_mask(hsv)))
    green_n = int(cv2.countNonZero(_green_mask(hsv)))
    red_r = red_n / total
    green_r = green_n / total

    return TrafficColor(_decide_color(red_n, green_n, red_r, green_r), red_r, green_r)


def crop_bbox(bgr: np.ndarray, xyxy, pad: int = 0):
    """xyxy bbox 로 BGR 자르기. pad 만큼 박스를 확장. 영역 밖이면 None."""
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return bgr[y1:y2, x1:x2]


def classify_bbox(bgr: np.ndarray, xyxy, pad: int = 0) -> TrafficColor:
    """프레임 전체 + bbox 좌표로 한 번에 분류."""
    patch = crop_bbox(bgr, xyxy, pad=pad)
    return classify_patch(patch)


def inspect_patch(bgr_patch: np.ndarray):
    """디버깅용 — TrafficColor + 마스크(red, green) 까지 반환."""
    if bgr_patch is None or bgr_patch.size == 0:
        empty = np.zeros((1, 1), dtype=np.uint8)
        return TrafficColor("unknown", 0.0, 0.0), empty, empty
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    rm = _red_mask(hsv)
    gm = _green_mask(hsv)
    total = max(1, hsv.shape[0] * hsv.shape[1])
    red_n = int(cv2.countNonZero(rm))
    green_n = int(cv2.countNonZero(gm))
    red_r = red_n / total
    green_r = green_n / total
    col = _decide_color(red_n, green_n, red_r, green_r)
    return TrafficColor(col, red_r, green_r), rm, gm


if __name__ == "__main__":
    # 간단 셀프 테스트: 합성 패치 색 판별
    import sys

    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
        if img is None:
            print(f"이미지 로드 실패: {sys.argv[1]}")
            sys.exit(1)
        print(classify_patch(img))
    else:
        red_patch = np.full((30, 30, 3), (0, 0, 220), dtype=np.uint8)
        green_patch = np.full((30, 30, 3), (0, 220, 0), dtype=np.uint8)
        gray_patch = np.full((30, 30, 3), (128, 128, 128), dtype=np.uint8)
        print("red  ->", classify_patch(red_patch))
        print("green->", classify_patch(green_patch))
        print("gray ->", classify_patch(gray_patch))
