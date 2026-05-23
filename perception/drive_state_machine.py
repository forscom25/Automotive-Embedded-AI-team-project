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

회전교차로 시퀀스 (좌/우 공통 ENTRY — 안전상 진입 직전 무조건 정지):
  우회전:  S → ROUNDABOUT_ENTRY(NPC peak 추적, 최소 1.5s) → ROUNDABOUT_RIGHT(R) → S
  좌회전:  S → ROUNDABOUT_ENTRY(NPC 무시, 1.5s 정지)      → ROUNDABOUT_LEFT(L)  → S

NPC peak detection (우회전 ENTRY 안에서만):
  ROUNDABOUT_ENTRY 중 NPC area_ratio 시계열 추적.
  - max 보다 일정 비율 이하로 줄어듦 (K프레임 연속) → NPC 멀어짐 → release
  - NPC 가 K프레임 연속 미검출 → 시야 밖 → release
  - safety timeout (ENTRY_MAX_WAIT_S) → 강제 release
  - 단 MIN_ENTRY_OBSERVE_S 이전엔 무조건 정지 (관측 시간 확보)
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
    "roundabout_right_t": 4.0,
    "roundabout_left_enter_t": 2.5,
    "roundabout_left_loop_t": 6.0,
    "roundabout_left_exit_t": 2.5,
    "min_entry_observe_s": 1.5,
    "entry_max_wait_s": 5.0,
    "ped_clear_ticks": 15,
    "stop_cooldown_s": 5.0,
    "roundabout_cooldown_s": 2.0,
    "npc_drop_ratio": 0.7,
    "npc_drop_frames": 5,
    "npc_lost_frames": 5,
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
        self.ENTRY_MAX_WAIT_S = float(cfg["entry_max_wait_s"])
        # ---- 보행자 서행 ----
        self.PED_CLEAR_TICKS = int(cfg["ped_clear_ticks"])
        # ---- Cooldown ----
        self.STOP_COOLDOWN_S = float(cfg["stop_cooldown_s"])
        self.ROUNDABOUT_COOLDOWN_S = float(cfg["roundabout_cooldown_s"])
        # ---- NPC peak detection ----
        self.NPC_DROP_RATIO = float(cfg["npc_drop_ratio"])
        self.NPC_DROP_FRAMES = int(cfg["npc_drop_frames"])
        self.NPC_LOST_FRAMES = int(cfg["npc_lost_frames"])

        self.state = DriveState.LANE_FOLLOWING
        self.state_entered_t = time.monotonic()
        self.log = log
        # 보행자 서행 — 표지판 미감지 누적 카운터
        self._no_ped_ticks = 0
        # 회전교차로 진입 시 lock 된 출구 방향 (Sign.TURN_LEFT / TURN_RIGHT)
        self._exit_dir: Optional[Sign] = None
        # 이벤트별 cooldown until time (monotonic)
        self._cooldown: dict = {}
        # NPC peak tracking (ROUNDABOUT_ENTRY 안에서 사용)
        self._npc_max_area: float = 0.0
        self._npc_drop_count: int = 0
        self._npc_lost_count: int = 0

    def _enter(self, new_state: DriveState):
        if new_state == self.state:
            return
        if self.log:
            print(f"[FSM] {self.state.name} -> {new_state.name}")
        self.state = new_state
        self.state_entered_t = time.monotonic()
        # ROUNDABOUT_ENTRY 진입 시 NPC tracking 리셋
        if new_state == DriveState.ROUNDABOUT_ENTRY:
            self._npc_max_area = 0.0
            self._npc_drop_count = 0
            self._npc_lost_count = 0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.state_entered_t

    def _in_cooldown(self, sign: Sign) -> bool:
        return time.monotonic() < self._cooldown.get(sign, 0.0)

    def _set_cooldown(self, sign: Sign, duration: float):
        self._cooldown[sign] = time.monotonic() + duration

    def _update_npc_peak(self, npc_area: float):
        """NPC area_ratio 시계열 갱신 (ROUNDABOUT_ENTRY 안)."""
        if npc_area > 0.0:
            if npc_area > self._npc_max_area:
                self._npc_max_area = npc_area
            self._npc_lost_count = 0
            # max 의 일정 비율 이하로 떨어지면 drop_count 증가
            if (self._npc_max_area > 0.0 and
                npc_area < self._npc_max_area * self.NPC_DROP_RATIO):
                self._npc_drop_count += 1
            else:
                self._npc_drop_count = 0
        else:
            # NPC 미검출 — lost_count 증가, drop_count 리셋 (값을 모름)
            self._npc_lost_count += 1
            self._npc_drop_count = 0

    def _npc_should_release(self) -> bool:
        """NPC peak 후 멀어지거나 시야 밖이면 release True."""
        if self._npc_lost_count >= self.NPC_LOST_FRAMES:
            return True
        if self._npc_drop_count >= self.NPC_DROP_FRAMES:
            return True
        return False

    def _maybe_transition(self, p: Perception):
        sign = p.detected_sign
        st = self.state

        # ---- LANE_FOLLOWING: 모든 표지판 진입점 ----
        if st == DriveState.LANE_FOLLOWING:
            if sign == Sign.STOP and not self._in_cooldown(Sign.STOP):
                self._enter(DriveState.STOP_WAIT)
            elif sign == Sign.TRAFFIC_RED:
                self._enter(DriveState.RED_WAIT)
            elif sign == Sign.PEDESTRIAN:
                self._no_ped_ticks = 0
                self._enter(DriveState.SLOW_FOLLOWING)
            elif sign in (Sign.TURN_LEFT, Sign.TURN_RIGHT) \
                    and not self._in_cooldown(sign):
                # 좌/우 둘 다 ENTRY 거침 (진입 직전 최소 정지 — 안전 최우선).
                # 우회전: ENTRY 안에서 NPC peak detection.
                # 좌회전: NPC 무시, MIN_ENTRY_OBSERVE_S 만 정지 후 LEFT_ENTER.
                self._exit_dir = sign
                self._enter(DriveState.ROUNDABOUT_ENTRY)
            return

        # ---- SLOW_FOLLOWING: 보행자 표지판 사라질 때까지 ----
        if st == DriveState.SLOW_FOLLOWING:
            if sign == Sign.STOP and not self._in_cooldown(Sign.STOP):
                self._enter(DriveState.STOP_WAIT)
                return
            if sign == Sign.TRAFFIC_RED:
                self._enter(DriveState.RED_WAIT)
                return
            if sign == Sign.PEDESTRIAN:
                self._no_ped_ticks = 0
            else:
                self._no_ped_ticks += 1
                if self._no_ped_ticks >= self.PED_CLEAR_TICKS:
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
            # 우회전: NPC peak 추적 + 최소 관측 시간 보장 + timeout 안전망.
            self._update_npc_peak(p.npc_area_ratio)
            if self.elapsed < self.MIN_ENTRY_OBSERVE_S:
                return
            should_release = (
                self._npc_should_release()
                or self.elapsed >= self.ENTRY_MAX_WAIT_S
            )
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
        return ("S", 0.7)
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
