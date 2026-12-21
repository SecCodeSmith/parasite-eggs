"""CUDA GPU check: training and evaluation refuse to run silently on the CPU."""

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger("parasite_eggs.gpu")

BYTES_PER_GB = 1024**3
CPU_DEVICE = "cpu"


class GpuUnavailableError(RuntimeError):
    """Raised when no usable CUDA device is present."""


@dataclass(frozen=True)
class GpuInfo:
    device_index: int
    name: str
    total_vram_gb: float
    torch_version: str
    cuda_version: str | None


def require_cuda(device_index: int = 0) -> GpuInfo:
    if not torch.cuda.is_available():
        raise GpuUnavailableError(
            "CUDA is not available. Install a CUDA-enabled torch build and a current GPU driver, "
            "or opt in to slow CPU training explicitly with --device cpu."
        )
    properties = torch.cuda.get_device_properties(device_index)
    return GpuInfo(
        device_index=device_index,
        name=properties.name,
        total_vram_gb=properties.total_memory / BYTES_PER_GB,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )


def device_name(device: str) -> str:
    if device == CPU_DEVICE or not torch.cuda.is_available():
        return CPU_DEVICE
    return torch.cuda.get_device_name(int(device))


def describe(info: GpuInfo) -> str:
    return "\n".join(
        (
            f"GPU {info.device_index}: {info.name}",
            f"VRAM: {info.total_vram_gb:.1f} GB",
            f"torch: {info.torch_version}",
            f"CUDA: {info.cuda_version}",
        )
    )


def run_cli(args) -> int:
    try:
        info = require_cuda(args.device_index)
    except GpuUnavailableError as error:
        logger.error("%s", error)
        return 1
    print(describe(info))
    return 0
