"""
주행 상태머신.

Perception (인지 결과 packaging) → DriveState 전이.

이 파일은 상태 판단 (planning) 전용:
  - 인지(YOLO + HSV + sticky + size 게이팅)는 perception.sign_detector
  - 휠 명령/serial 송신/도로 추종은 호출자 (autodrive_*, test_state_kbd 등)

Sign enum 은 perception.sign_detector 에서 정의됨. 본 모듈에서 re-export.

Task 매핑:
  Task1  회전교차로 좌/우    -> Sign.TURN_LEFT / TURN_RIGHT
  Task2  표지판 정지/보행자   -> Sign.STOP / PEDESTRIAN
  Task3  신호등              -> Sign.TRAFFIC_RED / TRAFFIC_GREEN
  Task4  회전교차로 NPC      -> npc_area_ratio (Sign 아님, 별도 채널).
                                turn_right 진입 시에만 yield (turn_left 무시).

회전교차로 시퀀스 (좌/우 공통 ENTRY — 표지로 출구 방향 lock):
  우회전:  S → ROUNDABOUT_ENTRY(NPC v2, 최소 1.5s) → ROUNDABOUT_RIGHT(R) → S
  좌회전:  S → ROUNDABOUT_ENTRY(NPC 무시, 1.5s 정지) → LEFT_ENTER → LEFT_LOOP → LEFT_EXIT → S

NPC release (우회전 ENTRY 안에서만) — 절대 크기 + cx 위치 2가지:
  WAIT 조건:
    1) area > HARD_DANGER (0.04) — 너무 가까이
    2) cx_norm < LEFT_CX (0.4)   — 9시 위치 (곧 내 앞 막음)
  RELEASE: 위 둘 다 미해당.

  YOLO dropout 대응:
    - 검출됨 매 프레임: area/cx 메모리에 저장
    - 단기 미검출 (< LOST_FRAMES): 메모리 값으로 판단 (false negative 방어)
    - 장기 미검출 (≥ LOST_FRAMES): 실제 시야 밖 → 메모리 초기화 + RELEASE

기타:
  - NPC K프레임 연속 미검출 → 시야 밖 → release
  - MIN_ENTRY_OBSERVE_S 이전엔 무조건 정지 (관측 시간 확보)
  - 무한 대기 방지용 timeout 은 의도적으로 제거. NPC 가 계속 위험 영역이면 계속 대기.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, Optional, Tuple

from .sign_detector import Sign  # re-export

__all__ = [
    "Sign",
    "DriveState",
    "Perception",
    "DriveStateMachine",
    "state_to_intent_speed",
    "load_config",
]


# ============================================================
# 0. Config loader
# ============================================================

_DEFAULTS: Dict[str, float] = {
    "stop_duration_s": 3.0,
    "roundabout_right_t": 4.5,
    "roundabout_left_enter_t": 2.5,
    "roundabout_left_loop_t": 6.0,
    "roundabout_left_exit_t": 2.5,
    "min_entry_observe_s": 1.5,
    "slow_duration_s": 4.0,
    "stop_cooldown_s": 5.0,
    "roundabout_cooldown_s": 2.0,
    # NPC release v2 (옵션 A — trend + 0.03/0.04 두 단계 + cx 위치)
    "npc_danger_area_ratio": 0.03,
    "npc_hard_danger_area_ratio": 0.04,
    "npc_trend_window": 6,
    "npc_lost_frames": 5,
    "npc_left_cx_threshold": 0.4,
    "npc_right_cx_threshold": 0.6,
    # Roundabout sign 위치별 분기 (center 모드 / side 모드).
    # center band: 표지판 cx 가 이 영역이면 confirmed 즉시 ENTRY.
    # 그 밖이면 side 모드 — 사라짐 N프레임 후 ENTRY.
    "roundabout_sign_center_lo": 0.35,
    "roundabout_sign_center_hi": 0.65,
    "roundabout_sign_lost_frames": 5,
    # Raw steer 로 곡선/직선 binary 구분. 곡선 중에는 cx 무시하고 side 강제.
    # (cx 보정 식 gain*steer 은 사용 X.)
    "yaw_steer_threshold": 0.40,
}

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "configs", "drive_state_machine.json"
)


def load_config(json_path: Optional[str] = None) -> Dict[str, float]:
    """configs/drive_state_machine.json 로드 → _DEFAULTS 와 merge.

    파일 없거나 파싱 실패 시 _DEFAULTS 복사본 리턴.
    '_' 시작 키는 메타 (코멘트) 로 보고 무시.
    """
    path = json_path or DEFAULT_CONFIG_PATH
    cfg = dict(_DEFAULTS)
    if not os.path.exists(path):
        return cfg
    try:
        with open(path) as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[drive_state_machine] config JSON 로드 실패 ({path}): {e}")
        return cfg
    for k, v in raw.items():
        if k.startswith("_") or k not in _DEFAULTS:
            continue
        if isinstance(v, (int, float)):
            cfg[k] = v
    return cfg


# ============================================================
# 1. DriveState enum
# ============================================================

class DriveState(Enum):
    LANE_FOLLOWING = auto()              # 기본 도로 추종 (intent=S)
    SLOW_FOLLOWING = auto()              # 보행자 서행 (intent=S, speed*0.7)
    STOP_WAIT = auto()                   # STOP 표지판: 시간 만료 후 출발
    RED_WAIT = auto()                    # 적색 신호: GREEN 봐야만 출발 (timeout 없음)
    ROUNDABOUT_ENTRY = auto()            # 우회전 진입 yield (NPC peak detection)
    ROUNDABOUT_RIGHT = auto()            # 우회전 — 3시 방향 진입+탈출 (R)
    # 좌회전 회전교차로: 반시계 — R(진입) → L(빙글 ~270°) → R(탈출)
    ROUNDABOUT_LEFT_ENTER = auto()       # 진입 phase (R)
    ROUNDABOUT_LEFT_LOOP = auto()        # 반시계 호 phase (L)
    ROUNDABOUT_LEFT_EXIT = auto()        # 탈출 phase (R)


# ============================================================
# 2. Perception — 인지 결과 packaging (FSM 입력)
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
    sign_area_ratio: float = 0.0
    sign_bbox: Optional[Tuple[float, float, float, float]] = None
    # NPC — turn_right 진입 yield 용. area_ratio = 박스면적 / 프레임면적.
    npc_bbox: Optional[Tuple[float, float, float, float]] = None
    npc_area_ratio: float = 0.0
    # Yaw proxy — 직전 frame 의 raw P controller steer 출력 (시각 frame, INVERT 미적용).
    # 회전교차로 표지의 cx 분류 보정 (center/side) — 로버 선회 중일 때 표지가
    # 시야 중앙으로 매핑되는 false-center 방어. baseline 차감 없는 raw 값 사용.
    # 0 = 직진. mount offset 정도는 YAW_STEER_THRESHOLD 로 흡수.
    rover_steer_cmd: float = 0.0


# ============================================================
# 3. 상태머신
# ============================================================

class DriveStateMachine:
    """Perception → DriveState 전이. 제어는 호출자가 처리.

    튜닝 파라미터는 configs/drive_state_machine.json 에서 로드.
    개별 override 는 __init__ 의 `config` 인자 (dict) 로.
    """

    def __init__(self,
                 log: bool = True,
                 config: Optional[Dict[str, float]] = None,
                 config_path: Optional[str] = None):
        cfg = load_config(config_path)
        if config:
            cfg.update(config)

        # ---- 시간 상수 ----
        self.STOP_DURATION_S = float(cfg["stop_duration_s"])
        self.ROUNDABOUT_RIGHT_T = float(cfg["roundabout_right_t"])
        self.ROUNDABOUT_LEFT_ENTER_T = float(cfg["roundabout_left_enter_t"])
        self.ROUNDABOUT_LEFT_LOOP_T = float(cfg["roundabout_left_loop_t"])
        self.ROUNDABOUT_LEFT_EXIT_T = float(cfg["roundabout_left_exit_t"])
        self.MIN_ENTRY_OBSERVE_S = float(cfg["min_entry_observe_s"])
        # ---- 보행자 서행 (음성 1회성 이벤트 → 타이머로 N초 서행 후 자동 복귀) ----
        self.SLOW_DURATION_S = float(cfg["slow_duration_s"])
        # ---- Cooldown ----
        self.STOP_COOLDOWN_S = float(cfg["stop_cooldown_s"])
        self.ROUNDABOUT_COOLDOWN_S = float(cfg["roundabout_cooldown_s"])
        # ---- NPC release (절대 크기 HARD + cx 좌측 임계만) ----
        self.NPC_HARD_DANGER_AREA = float(cfg["npc_hard_danger_area_ratio"])
        self.NPC_LEFT_CX = float(cfg["npc_left_cx_threshold"])
        # 미사용이지만 config 호환성 위해 로드만 (필요 시 다시 사용)
        self.NPC_DANGER_AREA = float(cfg.get("npc_danger_area_ratio", 0.025))
        self.NPC_RIGHT_CX = float(cfg.get("npc_right_cx_threshold", 0.6))
        self.NPC_TREND_WINDOW = int(cfg.get("npc_trend_window", 6))
        self.NPC_LOST_FRAMES = int(cfg.get("npc_lost_frames", 5))
        # ---- Roundabout sign 위치별 분기 ----
        self.SIGN_CENTER_LO = float(cfg["roundabout_sign_center_lo"])
        self.SIGN_CENTER_HI = float(cfg["roundabout_sign_center_hi"])
        self.SIGN_LOST_FRAMES = int(cfg["roundabout_sign_lost_frames"])
        self.YAW_STEER_THRESHOLD = float(cfg.get("yaw_steer_threshold", 0.40))

        self.state = DriveState.LANE_FOLLOWING
        self.state_entered_t = time.monotonic()
        self.log = log
        # 회전교차로 진입 시 lock 된 출구 방향 (Sign.TURN_LEFT / TURN_RIGHT)
        self._exit_dir: Optional[Sign] = None
        # 이벤트별 cooldown until time (monotonic)
        self._cooldown: dict = {}
        # NPC release — 마지막 검출값 기억 (YOLO dropout 대응) + lost 카운터
        self._last_npc_area: float = 0.0
        self._last_npc_cx: float = 0.5
        self._npc_lost_count: int = 0
        # Side 표지판 사라짐 추적 — LANE_FOLLOWING 안에서만 활성
        self._pending_exit_dir: Optional[Sign] = None
        self._pending_lost: int = 0
        self._pending_first_t: float = 0.0

    def _enter(self, new_state: DriveState):
        if new_state == self.state:
            return
        if self.log:
            print(f"[FSM] {self.state.name} -> {new_state.name}")
        self.state = new_state
        self.state_entered_t = time.monotonic()
        # ROUNDABOUT_ENTRY 진입 시 NPC 메모리 리셋 (이전 회전교차로 잔상 방지)
        if new_state == DriveState.ROUNDABOUT_ENTRY:
            self._last_npc_area = 0.0
            self._last_npc_cx = 0.5
            self._npc_lost_count = 0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.state_entered_t

    def _in_cooldown(self, sign: Sign) -> bool:
        return time.monotonic() < self._cooldown.get(sign, 0.0)

    def _set_cooldown(self, sign: Sign, duration: float):
        self._cooldown[sign] = time.monotonic() + duration

    @staticmethod
    def _sign_cx_norm(p: Perception) -> Optional[float]:
        """Perception.sign_bbox → 정규화된 cx (0=좌, 1=우). bbox 없으면 None."""
        if p.sign_bbox is None or p.image_width <= 0:
            return None
        x1, _, x2, _ = p.sign_bbox
        return 0.5 * (float(x1) + float(x2)) / float(p.image_width)

    def _reset_pending(self):
        self._pending_exit_dir = None
        self._pending_lost = 0
        self._pending_first_t = 0.0

    def _npc_v2_should_release(self, p: Perception) -> bool:
        """NPC release — 절대 크기 (area_ratio) + cx 위치 2가지.

        YOLO dropout 대응:
          - 검출됨: area/cx 갱신, lost_count 리셋
          - 미검출 (lost < LOST_FRAMES): 마지막 값으로 판단 (단기 dropout 무시)
          - 미검출 (lost >= LOST_FRAMES): 시야 밖으로 간주 → RELEASE

        WAIT 조건 (둘 중 하나라도 해당):
          1) area > NPC_HARD_DANGER_AREA (너무 가까이)
          2) cx_norm < NPC_LEFT_CX (9시 위치, 곧 내 앞을 막을 위치)
        """
        # ---- 검출 갱신 / 메모리 사용 분기 ----
        if p.npc_area_ratio > 0.0:
            # 신규 검출 — 메모리 갱신
            area = float(p.npc_area_ratio)
            if p.npc_bbox is not None and p.image_width > 0:
                cx_norm = 0.5 * (p.npc_bbox[0] + p.npc_bbox[2]) / float(p.image_width)
            else:
                cx_norm = 0.5
            self._last_npc_area = area
            self._last_npc_cx = cx_norm
            self._npc_lost_count = 0
        else:
            # 미검출 — lost 카운트 증가
            self._npc_lost_count += 1
            if self._npc_lost_count >= self.NPC_LOST_FRAMES:
                # 충분히 오래 안 보임 → 시야 밖, 메모리 무효화 + RELEASE
                self._last_npc_area = 0.0
                self._last_npc_cx = 0.5
                return True
            # 단기 dropout — 마지막 본 값으로 판단
            area = self._last_npc_area
            cx_norm = self._last_npc_cx

        # ---- 결정 (area + cx) ----
        if area > self.NPC_HARD_DANGER_AREA:
            return False  # 너무 가까이 → WAIT
        if cx_norm < self.NPC_LEFT_CX:
            return False  # 좌측 (9시) → WAIT
        return True

    def _maybe_transition(self, p: Perception):
        sign = p.detected_sign
        st = self.state

        # ---- LANE_FOLLOWING: 모든 표지판 진입점 ----
        if st == DriveState.LANE_FOLLOWING:
            if sign == Sign.STOP and not self._in_cooldown(Sign.STOP):
                self._reset_pending()
                self._enter(DriveState.STOP_WAIT)
                return
            if sign == Sign.TRAFFIC_RED:
                self._reset_pending()
                self._enter(DriveState.RED_WAIT)
                return
            if sign == Sign.PEDESTRIAN:
                self._reset_pending()
                self._enter(DriveState.SLOW_FOLLOWING)
                return

            # ---- TURN_LEFT / TURN_RIGHT: 모드는 첫 검출 시점에 lock ----
            # 차량이 lane following 으로 90° 꺾는 도중 sign 이 시야 안에서
            # 중앙으로 휩쓸려 와도 mode 유지 (side 모드 → center 로 upgrade X).
            is_turn = (sign in (Sign.TURN_LEFT, Sign.TURN_RIGHT)
                       and not self._in_cooldown(sign))

            # side 모드 lock 중: cx 무시. 같은 sign 보이면 lost 리셋,
            # 그 외 (다른 sign / NONE) 는 lost++.
            if self._pending_exit_dir is not None:
                if is_turn and sign == self._pending_exit_dir:
                    self._pending_lost = 0
                    return
                self._pending_lost += 1
                if self._pending_lost >= self.SIGN_LOST_FRAMES:
                    exit_dir = self._pending_exit_dir
                    elapsed_track = time.monotonic() - self._pending_first_t
                    if self.log:
                        print(f"[FSM] side {exit_dir.name} disappeared after "
                              f"{elapsed_track:.2f}s -> ROUNDABOUT_ENTRY")
                    self._reset_pending()
                    self._exit_dir = exit_dir
                    self._enter(DriveState.ROUNDABOUT_ENTRY)
                return

            # 첫 검출 (pending 비어있음) — cx 기반 center/side + 곡선 중엔 side 강제
            if is_turn:
                cx_norm = self._sign_cx_norm(p)
                cx_in_band = (
                    cx_norm is None
                    or self.SIGN_CENTER_LO <= cx_norm <= self.SIGN_CENTER_HI
                )
                # raw steer 로 곡선/직선 binary 판별. 곡선 중이면 cx 신뢰 X → side 강제.
                yaw = p.rover_steer_cmd
                in_curve = abs(yaw) > self.YAW_STEER_THRESHOLD
                in_center = cx_in_band and not in_curve
                if in_center:
                    if self.log:
                        cx_str = "n/a" if cx_norm is None else f"{cx_norm:.2f}"
                        print(f"[FSM] center {sign.name} cx={cx_str} "
                              f"area={p.sign_area_ratio:.4f} "
                              f"steer={yaw:+.2f} (straight) -> ROUNDABOUT_ENTRY")
                    self._exit_dir = sign
                    self._enter(DriveState.ROUNDABOUT_ENTRY)
                    return
                self._pending_exit_dir = sign
                self._pending_first_t = time.monotonic()
                self._pending_lost = 0
                if self.log:
                    why = ("curve→side" if cx_in_band and in_curve
                           else "cx-edge→side")
                    print(f"[FSM] side {sign.name} tracking start "
                          f"cx={cx_norm:.2f} "
                          f"area={p.sign_area_ratio:.4f} "
                          f"steer={yaw:+.2f} ({why})")
            return

        # ---- SLOW_FOLLOWING: 보행자 명령 후 N초 서행 → 자동 복귀 ----
        # 음성 명령은 1회성 이벤트(매 틱 presence 아님)라 presence 기반 종료는
        # 진입 직후 바로 풀려버린다. STOP_WAIT 처럼 타이머로 종료한다
        # ("한 번 외침 → N초 서행 → 자동 복귀"). 결정론적·시연 안정.
        if st == DriveState.SLOW_FOLLOWING:
            if sign == Sign.STOP and not self._in_cooldown(Sign.STOP):
                self._enter(DriveState.STOP_WAIT)
                return
            if sign == Sign.TRAFFIC_RED:
                self._enter(DriveState.RED_WAIT)
                return
            if sign == Sign.PEDESTRIAN:
                # 서행 중 재발화 → 타이머 갱신(서행 연장)
                self.state_entered_t = time.monotonic()
            elif self.elapsed >= self.SLOW_DURATION_S:
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # ---- STOP_WAIT: 3초 정지 후 cruise + cooldown ----
        if st == DriveState.STOP_WAIT:
            if self.elapsed >= self.STOP_DURATION_S:
                self._set_cooldown(Sign.STOP, self.STOP_COOLDOWN_S)
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # ---- RED_WAIT: GREEN 봐야만 출발 ----
        if st == DriveState.RED_WAIT:
            if sign == Sign.TRAFFIC_GREEN:
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # ---- ROUNDABOUT_ENTRY: 진입 직전 정지 (좌/우 공통, exit_dir 따라 분기) ----
        if st == DriveState.ROUNDABOUT_ENTRY:
            # 좌회전: NPC 무시, 최소 관측 시간만 채우고 LEFT_ENTER 로 진행.
            if self._exit_dir == Sign.TURN_LEFT:
                if self.elapsed >= self.MIN_ENTRY_OBSERVE_S:
                    self._enter(DriveState.ROUNDABOUT_LEFT_ENTER)
                return
            # 우회전: NPC v2 평가 + 최소 관측 시간 보장.
            # 매 tick history 누적 (release 판단과 무관).
            should_release = self._npc_v2_should_release(p)
            if self.elapsed < self.MIN_ENTRY_OBSERVE_S:
                return
            if should_release:
                self._enter(DriveState.ROUNDABOUT_RIGHT)
            return

        # ---- ROUNDABOUT_RIGHT/LEFT: open-loop 시간 후 cruise + cooldown ----
        if st == DriveState.ROUNDABOUT_RIGHT:
            if self.elapsed >= self.ROUNDABOUT_RIGHT_T:
                self._set_cooldown(Sign.TURN_RIGHT, self.ROUNDABOUT_COOLDOWN_S)
                self._set_cooldown(Sign.TURN_LEFT, self.ROUNDABOUT_COOLDOWN_S)
                self._exit_dir = None
                self._enter(DriveState.LANE_FOLLOWING)
            return

        # ---- 좌회전 3 phase: ENTER(R) → LOOP(L) → EXIT(R) → LANE ----
        if st == DriveState.ROUNDABOUT_LEFT_ENTER:
            if self.elapsed >= self.ROUNDABOUT_LEFT_ENTER_T:
                self._enter(DriveState.ROUNDABOUT_LEFT_LOOP)
            return

        if st == DriveState.ROUNDABOUT_LEFT_LOOP:
            if self.elapsed >= self.ROUNDABOUT_LEFT_LOOP_T:
                self._enter(DriveState.ROUNDABOUT_LEFT_EXIT)
            return

        if st == DriveState.ROUNDABOUT_LEFT_EXIT:
            if self.elapsed >= self.ROUNDABOUT_LEFT_EXIT_T:
                self._set_cooldown(Sign.TURN_RIGHT, self.ROUNDABOUT_COOLDOWN_S)
                self._set_cooldown(Sign.TURN_LEFT, self.ROUNDABOUT_COOLDOWN_S)
                self._exit_dir = None
                self._enter(DriveState.LANE_FOLLOWING)
            return

    def tick(self, p: Perception) -> DriveState:
        """Perception 받아 상태 전이 후 현재 state 반환."""
        self._maybe_transition(p)
        return self.state


# ============================================================
# 4. State → (CNN intent, speed_factor) — 호출자 편의 매핑
# ============================================================

def state_to_intent_speed(state: DriveState) -> Tuple[str, float]:
    """DriveState → (intent ∈ {L,S,R}, speed_factor ∈ [0,1])."""
    if state == DriveState.LANE_FOLLOWING:
        return ("S", 1.0)
    if state == DriveState.SLOW_FOLLOWING:
        return ("S", 0.65)
    if state == DriveState.STOP_WAIT:
        return ("S", 0.0)
    if state == DriveState.RED_WAIT:
        return ("S", 0.0)
    if state == DriveState.ROUNDABOUT_ENTRY:
        return ("S", 0.0)
    if state == DriveState.ROUNDABOUT_RIGHT:
        return ("R", 1.0)
    if state == DriveState.ROUNDABOUT_LEFT_ENTER:
        return ("R", 1.0)
    if state == DriveState.ROUNDABOUT_LEFT_LOOP:
        return ("L", 1.0)
    if state == DriveState.ROUNDABOUT_LEFT_EXIT:
        return ("R", 1.0)
    return ("S", 1.0)
