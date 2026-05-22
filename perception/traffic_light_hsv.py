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

from dataclasses import dataclass

import cv2
import numpy as np


# HSV 임계값 (트랙에서 튜닝)
# (low_h, low_s, low_v), (high_h, high_s, high_v)
RED_RANGES = (
    ((75, 0, 122), (128, 255, 255)),
)
GREEN_RANGE = ((40, 60, 60), (90,
                               255, 255))

# 박스 안에서 색 픽셀이 차지해야 하는 최소 비율 (이하면 unknown)
MIN_PIXEL_RATIO = 0.02
# 한쪽이 다른쪽보다 이 배 이상 많으면 그 색으로 결정 (애매하면 unknown)
DOMINANCE_RATIO = 1.5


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

    if red_r < MIN_PIXEL_RATIO and green_r < MIN_PIXEL_RATIO:
        return TrafficColor("unknown", red_r, green_r)
    if red_n >= DOMINANCE_RATIO * max(1, green_n):
        return TrafficColor("red", red_r, green_r)
    if green_n >= DOMINANCE_RATIO * max(1, red_n):
        return TrafficColor("green", red_r, green_r)
    return TrafficColor("unknown", red_r, green_r)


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
    if red_r < MIN_PIXEL_RATIO and green_r < MIN_PIXEL_RATIO:
        col = "unknown"
    elif red_n >= DOMINANCE_RATIO * max(1, green_n):
        col = "red"
    elif green_n >= DOMINANCE_RATIO * max(1, red_n):
        col = "green"
    else:
        col = "unknown"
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
