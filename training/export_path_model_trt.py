"""ver3 path 모델 → ONNX → TensorRT engine 변환.

DualResNet18PathRegressor 를 ONNX 로 export 후 trtexec 로 FP16 engine 빌드.

입력:
  cam0: (1, 3, 224, 224) float32 — IMAGENET 정규화된 텐서
  cam1: (1, 3, 224, 224) float32
  intent: (1,) int64 — 0/1/2 (L/S/R)

출력:
  pred: (1, 10) float32 — cam0 5점 (x×5) + cam1 5점 (x×5), normalized [-1, +1]

실행:
  # 1) ONNX export (PyTorch 만 있으면 됨)
  $ python3 training/export_path_model_trt.py --to onnx

  # 2) TRT engine 빌드 (Jetson 에 trtexec 있어야 함)
  $ python3 training/export_path_model_trt.py --to trt

  # 3) 둘 다
  $ python3 training/export_path_model_trt.py --to both

  # 결과: weights/rover_model_trained_0522_ver3.onnx, .engine
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROVER_DIR = os.path.dirname(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, ROVER_DIR)

import torch

from models.dual_road_path_model import DualResNet18PathRegressor


DEFAULT_PT = os.path.join(PROJECT_DIR, "weights", "rover_model_trained_0522_ver3.pth")
INPUT_SIZE = 224  # TEST_TRANSFORMS 와 동일


def find_trtexec():
    """trtexec 바이너리 위치. Jetson 표준 경로 fallback."""
    p = shutil.which("trtexec")
    if p:
        return p
    candidates = [
        "/usr/src/tensorrt/bin/trtexec",
        "/usr/local/tensorrt/bin/trtexec",
        "/opt/nvidia/tensorrt/bin/trtexec",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def export_onnx(pt_path, onnx_path):
    print(f"[onnx] PyTorch 모델 로드: {pt_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DualResNet18PathRegressor(pretrained=False, freeze_backbone=False).to(device)
    sd = torch.load(pt_path, map_location=device, weights_only=False)
    model.load_state_dict(sd)
    model.eval()

    # Dummy inputs
    cam0 = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
    cam1 = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
    intent = torch.zeros(1, dtype=torch.long, device=device)

    # Sanity check — original
    with torch.no_grad():
        out_orig = model(cam0, cam1, intent)
    print(f"[onnx] PyTorch 추론 OK. output shape: {tuple(out_orig.shape)}")

    print(f"[onnx] export → {onnx_path}")
    torch.onnx.export(
        model,
        (cam0, cam1, intent),
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["cam0", "cam1", "intent"],
        output_names=["pred"],
        dynamic_axes={
            "cam0":  {0: "batch"},
            "cam1":  {0: "batch"},
            "intent": {0: "batch"},
            "pred":  {0: "batch"},
        },
    )
    print(f"[onnx] 완료. 파일 크기: {os.path.getsize(onnx_path)/1024/1024:.1f} MB")

    # Optional: ONNX 검증
    try:
        import onnx
        m = onnx.load(onnx_path)
        onnx.checker.check_model(m)
        print(f"[onnx] checker OK")
    except ImportError:
        print(f"[onnx] (onnx 패키지 없어 checker skip)")
    except Exception as e:
        print(f"[onnx] checker 경고: {e}")


def build_trt(onnx_path, engine_path, fp16=True, workspace_mb=512, opt_level=2):
    """TRT engine 빌드.

    Jetson 메모리 제약 (7.4GB) 대응:
      - workspace_mb: 기본 512 (이전 2048 → OOM). 1024 까지 시도 가능.
      - opt_level: 기본 2 (default 5 보다 메모리/시간 ↓, 약간 느린 engine 가능).
        — 1=가장 빠른 빌드/메모리 최소
        — 3=균형
        — 5=최대 최적화 (메모리/시간 ↑)
    """
    trtexec = find_trtexec()
    if trtexec is None:
        print("[trt] trtexec 못 찾음. Jetson 에 TensorRT 설치돼있는지 확인.")
        print("       검색한 경로: PATH, /usr/src/tensorrt/bin, /usr/local/tensorrt/bin, /opt/nvidia/tensorrt/bin")
        sys.exit(1)
    print(f"[trt] trtexec: {trtexec}")

    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{workspace_mb}",
        f"--builderOptimizationLevel={opt_level}",
        # 고정 batch 1 (autodrive 추론용 — 동적 batch 필요 없음)
        f"--shapes=cam0:1x3x{INPUT_SIZE}x{INPUT_SIZE},cam1:1x3x{INPUT_SIZE}x{INPUT_SIZE},intent:1",
    ]
    if fp16:
        cmd.append("--fp16")

    print(f"[trt] build 시작 (fp16={fp16}, workspace={workspace_mb}MB, opt_level={opt_level})")
    print(f"[trt] cmd: {' '.join(cmd)}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"[trt] build 실패 ({dt:.1f}s, exit {result.returncode})")
        if result.returncode == -9:
            print("[trt] exit -9 = SIGKILL = OOM. 다음 시도:")
            print("       1) VSCode SSH 세션 / 다른 무거운 프로세스 종료")
            print("       2) --workspace 줄이기 (현재 {}, 시도: 256)".format(workspace_mb))
            print("       3) --opt-level 줄이기 (현재 {}, 시도: 1)".format(opt_level))
        print("--- stdout ---")
        print(result.stdout[-2000:])
        print("--- stderr ---")
        print(result.stderr[-2000:])
        sys.exit(result.returncode)
    print(f"[trt] build 완료 ({dt:.1f}s).  파일 크기: {os.path.getsize(engine_path)/1024/1024:.1f} MB")


def benchmark_trt(engine_path, pth_path=None, n_iter=200):
    """추론 속도 측정. pth_path 주어지면 PyTorch 와 정확도/속도 비교."""
    from models.path_trt_inference import PathTrtModel
    from models.dual_road_path_model import DualResNet18PathRegressor

    dev = torch.device("cuda")
    trt_m = PathTrtModel(engine_path, device="cuda")

    cam0 = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=dev)
    cam1 = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=dev)
    intent = torch.zeros(1, dtype=torch.long, device=dev)

    # Warmup
    for _ in range(10):
        _ = trt_m(cam0, cam1, intent)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = trt_m(cam0, cam1, intent)
    torch.cuda.synchronize()
    dt_trt = time.perf_counter() - t0
    print(f"[bench] TRT: {dt_trt*1000/n_iter:.2f} ms/iter")

    if pth_path and os.path.exists(pth_path):
        pt = DualResNet18PathRegressor(pretrained=False).to(dev)
        pt.load_state_dict(torch.load(pth_path, map_location=dev, weights_only=False))
        pt.eval()
        with torch.no_grad():
            for _ in range(10):
                _ = pt(cam0, cam1, intent)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_iter):
                _ = pt(cam0, cam1, intent)
            torch.cuda.synchronize()
        dt_pt = time.perf_counter() - t0
        print(f"[bench] PyTorch: {dt_pt*1000/n_iter:.2f} ms/iter")
        print(f"[bench] speedup: {dt_pt/dt_trt:.2f}x")

        # 정확도 비교
        with torch.no_grad():
            out_pt = pt(cam0, cam1, intent)
        out_trt = trt_m(cam0, cam1, intent)
        diff = (out_pt - out_trt).abs()
        print(f"[bench] output max abs diff: {diff.max().item():.6f}")
        print(f"[bench] output mean abs diff: {diff.mean().item():.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", default=DEFAULT_PT, help="입력 PyTorch .pth")
    parser.add_argument("--to", choices=["onnx", "trt", "both"], default="both")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--workspace", type=int, default=512,
                        help="TRT build workspace MB (메모리 부족 시 256/128 시도)")
    parser.add_argument("--opt-level", type=int, default=2, dest="opt_level",
                        help="TRT builder optimization level (1=빠름/저메모리, 5=최대)")
    parser.add_argument("--bench", action="store_true", help="TRT engine 추론 속도 측정")
    args = parser.parse_args()

    if not os.path.exists(args.pt):
        print(f"[error] PyTorch 모델 없음: {args.pt}")
        sys.exit(1)

    base = os.path.splitext(args.pt)[0]
    onnx_path = base + ".onnx"
    engine_path = base + ".engine"

    if args.to in ("onnx", "both"):
        export_onnx(args.pt, onnx_path)
    if args.to in ("trt", "both"):
        if not os.path.exists(onnx_path):
            print(f"[error] ONNX 파일 없음 (먼저 --to onnx 또는 both): {onnx_path}")
            sys.exit(1)
        build_trt(onnx_path, engine_path, fp16=args.fp16,
                  workspace_mb=args.workspace, opt_level=args.opt_level)
    if args.bench:
        if not os.path.exists(engine_path):
            print(f"[error] engine 파일 없음: {engine_path}")
            sys.exit(1)
        benchmark_trt(engine_path, pth_path=args.pt)


if __name__ == "__main__":
    main()
