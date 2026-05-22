"""각 휠의 stall 임계 (회전을 시작하는 최소 명령값) 측정.

사용:
  1. rover 를 들어올려 휠을 공중에 띄움
  2. 다른 rover 프로그램 모두 종료 (serial 포트 점유 해제)
  3. python3 project/debug_wheel_stall.py
  4. 화면 안내대로 한 단계씩 Enter 로 진행하며 회전 시작 여부 관찰
  5. 모든 측정 끝나면 결과 요약이 출력됨

protocol: {"T":1, "L": <float>, "R": <float>}\n   음수=전진, 양수=후진 (펌웨어 컨벤션)
"""

import json
import sys
import time

import serial


ROVER_PORT = "/dev/ttyUSB0"
ROVER_BAUD = 115200

# 한 단계당 유지 시간 (초). 모터가 동작/비동작인지 사람이 판단할 여유.
HOLD_S = 1.5

# 측정 시퀀스. 작은 값부터 시작해서 임계를 찾을 때까지.
TEST_VALUES = [0.03, 0.05, 0.07, 0.10, 0.13, 0.15, 0.18, 0.20, 0.25, 0.30]

# 측정 방향: 음수 = 전진 (펌웨어 컨벤션). 후진도 확인하고 싶으면 +로 추가.
SIGN = -1.0


def send(ser, L, R):
    cmd = json.dumps({"T": 1, "L": L, "R": R}) + "\n"
    ser.write(cmd.encode())


def measure_one_wheel(ser, wheel):
    """wheel ∈ {'L','R'} 단독으로 명령. 회전 시작점 사용자 입력으로 기록."""
    print(f"\n========================================")
    print(f"  {wheel} 휠 단독 측정 (반대쪽은 0)")
    print(f"========================================")
    print(f"휠을 보면서, 회전 시작한 단계에서 'y' + Enter")
    print(f"아직 안 돌면 그냥 Enter 로 다음 단계")
    print(f"q 입력하면 이 휠 측정 중단\n")

    threshold = None
    for v in TEST_VALUES:
        cmd_val = SIGN * v
        if wheel == 'L':
            send(ser, cmd_val, 0.0)
        else:
            send(ser, 0.0, cmd_val)

        time.sleep(HOLD_S)
        ans = input(f"  {wheel} = {cmd_val:+.2f}  돌았나? [y / Enter / q]: ").strip().lower()

        # 명령 멈추고 다음 단계 준비
        send(ser, 0.0, 0.0)
        time.sleep(0.3)

        if ans == 'q':
            break
        if ans == 'y' and threshold is None:
            threshold = v
            print(f"  → {wheel} stall 임계 ≈ {v:.2f}")
            # 임계 찾았으면 한두 단계 더 보고 끝 (검증용)
            break

    return threshold


def main():
    print("== Wheel Stall Threshold Measurement ==")
    print(f"port:  {ROVER_PORT} @ {ROVER_BAUD}")
    print(f"hold:  {HOLD_S}s per step")
    print(f"sign:  {SIGN:+.1f}  (음수=전진)")
    print(f"steps: {TEST_VALUES}")
    print()
    input("휠 공중에 띄웠는지 확인하고 Enter ... ")

    try:
        ser = serial.Serial(ROVER_PORT, ROVER_BAUD, timeout=1)
    except Exception as e:
        print(f"[error] serial 연결 실패: {e}")
        return 1

    try:
        # 안전: 시작 시 0
        send(ser, 0.0, 0.0)
        time.sleep(0.3)

        L_thr = measure_one_wheel(ser, 'L')
        R_thr = measure_one_wheel(ser, 'R')

        print("\n========================================")
        print("  결과 요약")
        print("========================================")
        print(f"L stall 임계: {L_thr}")
        print(f"R stall 임계: {R_thr}")
        if L_thr is not None and R_thr is not None:
            ratio = max(L_thr, R_thr) / max(1e-6, min(L_thr, R_thr))
            print(f"비율 (큰쪽/작은쪽): {ratio:.2f}x")
            if ratio >= 1.5:
                print("→ stall 임계 비대칭 큼. 펌웨어 deadzone 또는 모터 자체 차이 의심.")
            else:
                print("→ stall 임계 비슷. 편향 원인은 회전 속도 차이 (2-B 측정 필요).")
        print()
    finally:
        try:
            send(ser, 0.0, 0.0)
            time.sleep(0.1)
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main() or 0)
