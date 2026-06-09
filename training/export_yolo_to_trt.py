"""
YOLOv8 .pt → TensorRT .engine export (Jetson 전용).

ultralytics 의 export() 가 내부적으로 .pt -> .onnx -> .engine 변환.
FP16 권장 (Jetson Orin 에서 FP32 대비 1.5~2배 빠름, 정확도 손실 거의 없음).

⚠️ engine 파일은 디바이스/TensorRT 버전 종속. 이 Jetson 에서 만든 engine 은
   다른 보드/PC 에서 못 씀. 반대로 PC 에서 만든 engine 도 Jetson 에서 못 씀.
   따라서 이 스크립트는 Jetson 에서 직접 실행해야 함.

사용:
  $ python3 project/training/export_yolo_to_trt.py
    -> 기본: project/weights/best.pt 를 FP16 imgsz=640 으로 변환
    -> 출력: project/weights/best.engine

옵션:
  --weights PATH    .pt 경로 (기본: project/weights/best.pt)
  --imgsz N         export 시 입력 크기 (기본 640).
                    런타임에 동일하게 써야 최대 성능.
                    test_sign_yolo_live / test_fsm_only 의 --imgsz 와 매칭.
  --fp32            FP16 끄기 (FP32 로 export). 정밀도 비교용.
  --workspace G     TRT workspace 크기 (GB). 기본 4. OOM 나면 낮춰서 시도.

소요 시간:
  Orin Nano 기준 best.pt 1회 export 약 3~10분.
  진행 상황은 ultralytics 가 자동으로 콘솔에 출력.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights",
                   default=os.path.join(PROJECT_DIR, "weights", "best.pt"),
                   help="export 대상 .pt 경로")
    p.add_argument("--imgsz", type=int, default=640,
                   help="export 입력 크기 (런타임과 일치 권장)")
    p.add_argument("--fp32", action="store_true",
                   help="FP16 끄고 FP32 로 export")
    p.add_argument("--workspace", type=int, default=4,
                   help="TRT workspace 크기 (GB)")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.weights):
        print(f"[error] 가중치 없음: {args.weights}")
        sys.exit(1)

    from ultralytics import YOLO

    half = not args.fp32
    print(f"[load] {args.weights}")
    print(f"[export] format=engine  imgsz={args.imgsz}  "
          f"half={half}  workspace={args.workspace}GB")
    t0 = time.time()

    model = YOLO(args.weights)
    out_path = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=half,
        device=0,
        workspace=args.workspace,
        verbose=True,
    )

    elapsed = time.time() - t0
    if isinstance(out_path, (list, tuple)):
        out_path = out_path[0] if out_path else None
    print(f"\n[done] {elapsed:.1f}s")
    print(f"[engine] {out_path}")
    if out_path and os.path.exists(out_path):
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"[size] {size_mb:.1f} MB")
    print()
    print("사용 예:")
    if out_path:
        print(f"  python3 project/debug/test_sign_yolo_live.py --weights {out_path} --conf 0.4 --web")
        print(f"  python3 project/debug/test_state_kbd.py --weights {out_path} --conf 0.5")


if __name__ == "__main__":
    main()
