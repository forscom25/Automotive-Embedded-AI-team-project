"""순수 조향 수학 — I/O / 스레드 의존성 없음, 단위 테스트 쉬움.

autodrive_road_following_dual_web.py 와 drive_road_following_dual_web.py 가
같은 식을 공유하되, 튜닝값은 호출자가 자기 모듈 상수로 WheelConfig /
SteerConfig 를 만들어 넘김 (예: autodrive 는 CORNER_GAIN=1.0 으로 더 빡세게,
drive_web 은 0.85 로 부드럽게).
"""

from dataclasses import dataclass


def clip(v, lim):
    return max(min(v, lim), -lim)


@dataclass(frozen=True)
class WheelConfig:
    max_speed: float
    max_steer: float
    wheel_max: float
    pivot_speed: float
    pivot_deadzone: float
    steer_trim: float
    corner_gain: float


def compute_LR(steer, speed, cfg: WheelConfig):
    """좌우 휠 분배.

    두 모드:
      |speed| ≈ 0  → pivot. 양쪽 휠 반대 방향. trim 미적용 (idle 회전 방지).
      |speed| > 0  → 차동 구동. 양쪽 휠 같은 방향, 안쪽만 느림. trim 적용.

    차동 구동:
      L = -v * (1 - (s+TRIM) * CORNER_GAIN)
      R = -v * (1 + (s+TRIM) * CORNER_GAIN)
    CORNER_GAIN < 1.0 이면 안쪽 휠도 같은 방향 → 자연스러운 코너.
    """
    v = clip(speed, cfg.max_speed)
    if abs(v) < cfg.pivot_deadzone:
        s = clip(steer, cfg.max_steer)
        L = clip(-s * cfg.pivot_speed, cfg.wheel_max)
        R = clip(+s * cfg.pivot_speed, cfg.wheel_max)
    else:
        s = clip(steer + cfg.steer_trim, cfg.max_steer)
        L = clip(-v * (1.0 - s * cfg.corner_gain), cfg.wheel_max)
        R = clip(-v * (1.0 + s * cfg.corner_gain), cfg.wheel_max)
    return L, R


@dataclass(frozen=True)
class SteerConfig:
    lookahead_idx: int
    cam0_x_offset: float
    cam1_x_offset: float
    w_cam0: float
    w_cam1: float
    w_asymmetry: float
    w_asymmetry_threshold: float
    steer_kp: float
    max_steer: float


def predictions_to_steer(nx0_arr, nx1_arr, cfg: SteerConfig):
    """5점 path 예측 → steer.

    각 카메라의 마운트 오프셋을 먼저 빼서 'rover 중앙 정렬 = err 0' 보정.
    LOOKAHEAD_IDX 점에서 err 계산. INVERT 는 호출 측에서 적용.
    """
    err0 = float(nx0_arr[cfg.lookahead_idx]) - cfg.cam0_x_offset
    err1 = float(nx1_arr[cfg.lookahead_idx]) - cfg.cam1_x_offset
    err_mean = 0.5 * (err0 + err1)
    direction = clip(err_mean / max(cfg.w_asymmetry_threshold, 1e-6), 1.0)
    w0 = max(0.0, cfg.w_cam0 - direction * cfg.w_asymmetry)
    w1 = max(0.0, cfg.w_cam1 + direction * cfg.w_asymmetry)
    err = (w0 * err0 + w1 * err1) / max(1e-6, (w0 + w1))
    return clip(cfg.steer_kp * err, cfg.max_steer), err
