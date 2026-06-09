"""TensorRT engine 으로 path 모델 추론 — PyTorch nn.Module 과 호환되는 인터페이스.

사용:
    from models.path_trt_inference import PathTrtModel

    trt_model = PathTrtModel("weights/rover_model_trained_0522_ver3.engine")
    # PyTorch 와 동일한 호출 방식
    pred = trt_model(cam0_tensor, cam1_tensor, intent_tensor)
    # pred: torch.Tensor (1, 10) on cuda

요구사항:
  - tensorrt (Jetson 설치 표준)
  - pycuda 또는 torch CUDA (텐서 입출력)

이 모듈은 torch 텐서로 입출력해서 autodrive 의 기존 흐름과 호환.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch


class PathTrtModel:
    """ver3 path 모델 .engine 파일을 로드해서 PyTorch 호출 방식으로 추론.

    nn.Module 흉내내기 위해 __call__ + eval() + to() 무동작 메서드 제공.
    """

    def __init__(self, engine_path: str, device: str = "cuda"):
        try:
            import tensorrt as trt
        except ImportError as e:
            raise RuntimeError(
                "tensorrt 패키지 없음. Jetson 에 TensorRT 가 설치돼야 함."
            ) from e

        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"engine 파일 없음: {engine_path}")

        self.device = torch.device(device)
        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self._logger) as runtime:
            self._engine = runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"engine deserialize 실패: {engine_path}")
        self._ctx = self._engine.create_execution_context()

        # I/O tensor 이름 / shape 사전 확인
        self._tensor_info = {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            dtype = trt.nptype(self._engine.get_tensor_dtype(name))
            shape = tuple(self._engine.get_tensor_shape(name))
            self._tensor_info[name] = {
                "is_input": mode == trt.TensorIOMode.INPUT,
                "dtype": dtype,
                "shape": shape,
            }
        print(f"[PathTrtModel] loaded: {engine_path}")
        for name, info in self._tensor_info.items():
            io = "IN " if info["is_input"] else "OUT"
            print(f"  {io} {name}: shape={info['shape']} dtype={info['dtype'].__name__}")

        # 출력 버퍼 (재사용)
        self._output_name = next(
            n for n, info in self._tensor_info.items() if not info["is_input"]
        )
        out_shape = self._tensor_info[self._output_name]["shape"]
        out_dtype = self._tensor_info[self._output_name]["dtype"]
        self._out_buf = torch.empty(out_shape, dtype=self._np_to_torch(out_dtype),
                                    device=self.device)

    @staticmethod
    def _np_to_torch(np_dtype):
        mapping = {
            np.float32: torch.float32,
            np.float16: torch.float16,
            np.int32: torch.int32,
            np.int64: torch.int64,
        }
        return mapping.get(np_dtype, torch.float32)

    def __call__(self, cam0: torch.Tensor, cam1: torch.Tensor,
                 intent: torch.Tensor) -> torch.Tensor:
        """PyTorch 호출 형식 호환. cam0/cam1: (B, 3, 224, 224) cuda float,
        intent: (B,) long. 반환: (B, 10) float."""
        # 입력 contiguous + cuda 보장
        cam0 = cam0.to(self.device).contiguous()
        cam1 = cam1.to(self.device).contiguous()
        intent = intent.to(self.device).contiguous()

        # 입력 dtype 변환 (engine 이 fp16 으로 빌드돼도 입력은 보통 fp32)
        in_dtype_cam = self._tensor_info["cam0"]["dtype"]
        if in_dtype_cam == np.float16:
            cam0 = cam0.half(); cam1 = cam1.half()
        else:
            cam0 = cam0.float(); cam1 = cam1.float()

        intent_dtype = self._tensor_info["intent"]["dtype"]
        if intent_dtype == np.int32:
            intent = intent.to(torch.int32)
        else:
            intent = intent.to(torch.int64)

        # 출력 dtype
        out_dtype = self._tensor_info[self._output_name]["dtype"]
        out_buf = self._out_buf.to(self._np_to_torch(out_dtype))

        # 텐서 주소 바인딩
        self._ctx.set_tensor_address("cam0", cam0.data_ptr())
        self._ctx.set_tensor_address("cam1", cam1.data_ptr())
        self._ctx.set_tensor_address("intent", intent.data_ptr())
        self._ctx.set_tensor_address(self._output_name, out_buf.data_ptr())

        # 현재 torch CUDA 스트림 사용
        stream = torch.cuda.current_stream().cuda_stream
        ok = self._ctx.execute_async_v3(stream_handle=stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 실패")
        torch.cuda.current_stream().synchronize()

        # PyTorch 와 동일한 float32 출력으로 반환
        return out_buf.float()

    # nn.Module 호환 (no-op)
    def eval(self):
        return self

    def to(self, device):
        # engine 은 빌드 시점에 디바이스 고정. no-op.
        return self

    def parameters(self):
        return iter(())


def load_path_model_auto(weights_dir: str, base_name: str, device: str = "cuda"):
    """`{base_name}.engine` 있으면 TRT, 없으면 PyTorch .pth 로드.

    autodrive 의 load_model 대체용. 반환은 (model, transform, guide_ys, orig_w).
    """
    from models.dual_road_path_model import (
        DualResNet18PathRegressor, TEST_TRANSFORMS, GUIDE_YS, ORIG_W,
    )

    engine_path = os.path.join(weights_dir, f"{base_name}.engine")
    pth_path = os.path.join(weights_dir, f"{base_name}.pth")

    if os.path.exists(engine_path):
        try:
            model = PathTrtModel(engine_path, device=device)
            print(f"[path-model] TensorRT engine 사용: {engine_path}")
            return model, TEST_TRANSFORMS, GUIDE_YS, ORIG_W
        except Exception as e:
            print(f"[path-model] TRT 로드 실패 ({e}) → PyTorch fallback")

    # Fallback: PyTorch
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"모델 파일 없음: {pth_path}")
    dev = torch.device(device)
    model = DualResNet18PathRegressor(pretrained=False, freeze_backbone=False)
    sd = torch.load(pth_path, map_location=dev, weights_only=False)
    model.load_state_dict(sd)
    model.eval().to(dev)
    print(f"[path-model] PyTorch .pth 사용: {pth_path}")
    return model, TEST_TRANSFORMS, GUIDE_YS, ORIG_W


def benchmark_compare(pth_path: str, engine_path: str, n_iter: int = 200):
    """PyTorch vs TRT 출력 일치 + 속도 비교."""
    from models.dual_road_path_model import DualResNet18PathRegressor

    dev = torch.device("cuda")
    pt = DualResNet18PathRegressor(pretrained=False).to(dev)
    pt.load_state_dict(torch.load(pth_path, map_location=dev, weights_only=False))
    pt.eval()

    trt_m = PathTrtModel(engine_path, device="cuda")

    # 동일 입력
    torch.manual_seed(0)
    cam0 = torch.randn(1, 3, 224, 224, device=dev)
    cam1 = torch.randn(1, 3, 224, 224, device=dev)
    intent = torch.zeros(1, dtype=torch.long, device=dev)

    with torch.no_grad():
        out_pt = pt(cam0, cam1, intent)
    out_trt = trt_m(cam0, cam1, intent)

    diff = (out_pt - out_trt).abs()
    print(f"  output max abs diff: {diff.max().item():.6f}")
    print(f"  output mean abs diff: {diff.mean().item():.6f}")
    print(f"  PyTorch[0]: {out_pt[0].tolist()}")
    print(f"  TRT    [0]: {out_trt[0].tolist()}")

    # 속도 측정
    import time
    # PyTorch
    with torch.no_grad():
        for _ in range(10):  # warmup
            _ = pt(cam0, cam1, intent)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            _ = pt(cam0, cam1, intent)
        torch.cuda.synchronize()
    dt_pt = time.perf_counter() - t0

    # TRT
    for _ in range(10):
        _ = trt_m(cam0, cam1, intent)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = trt_m(cam0, cam1, intent)
    torch.cuda.synchronize()
    dt_trt = time.perf_counter() - t0

    print(f"\n  PyTorch: {dt_pt*1000/n_iter:.2f} ms/iter")
    print(f"  TRT    : {dt_trt*1000/n_iter:.2f} ms/iter")
    print(f"  speedup: {dt_pt/dt_trt:.2f}x")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", required=True, help="원본 .pth 경로")
    parser.add_argument("--engine", required=True, help="비교할 .engine 경로")
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()
    benchmark_compare(args.pth, args.engine, args.n)
