"""Tests for parasite_eggs.gpu (spec: detector-training, GPU requirement).

Contract notes: GpuUnavailableError message mentions "CUDA-enabled torch build",
"GPU driver" and "--device cpu". Modules are imported inside tests so that a
missing module fails each test individually instead of the whole collection.
"""

import importlib
import logging
from types import SimpleNamespace

import pytest
import torch

from parasite_eggs.__main__ import main

LAPTOP_GPU_NAME = "NVIDIA GeForce RTX 4070 Laptop GPU"
LAPTOP_GPU_VRAM_BYTES = 8188 * 1024**2


def gpu_module():
    return importlib.import_module("parasite_eggs.gpu")


def cuda_unavailable() -> bool:
    return not torch.cuda.is_available()


requires_real_cuda = pytest.mark.skipif(cuda_unavailable(), reason="CUDA is not available on this machine")


@pytest.fixture
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def fake_laptop_gpu(monkeypatch):
    requested_indices = []

    def fake_properties(device):
        requested_indices.append(device)
        return SimpleNamespace(name=LAPTOP_GPU_NAME, total_memory=LAPTOP_GPU_VRAM_BYTES)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_properties)
    return requested_indices


def test_cuda_missing_raises_actionable_error(no_cuda):
    gpu = gpu_module()
    with pytest.raises(gpu.GpuUnavailableError) as excinfo:
        gpu.require_cuda()
    assert isinstance(excinfo.value, RuntimeError)


@pytest.mark.parametrize("phrase", ["CUDA-enabled torch build", "GPU driver", "--device cpu"])
def test_cuda_missing_message_mentions(no_cuda, phrase):
    gpu = gpu_module()
    with pytest.raises(gpu.GpuUnavailableError) as excinfo:
        gpu.require_cuda()
    assert phrase in str(excinfo.value)


def test_gpu_present_returns_info_with_name_and_vram(fake_laptop_gpu):
    gpu = gpu_module()
    info = gpu.require_cuda()
    assert info.name == LAPTOP_GPU_NAME
    assert info.total_vram_gb == pytest.approx(8.0, abs=0.05)
    assert info.device_index == 0
    assert info.torch_version == torch.__version__
    assert info.cuda_version == torch.version.cuda


def test_gpu_present_uses_requested_device_index(fake_laptop_gpu):
    gpu = gpu_module()
    info = gpu.require_cuda(device_index=1)
    assert info.device_index == 1
    assert fake_laptop_gpu == [1]


def test_describe_reports_name_vram_torch_and_cuda():
    gpu = gpu_module()
    info = gpu.GpuInfo(
        device_index=0,
        name=LAPTOP_GPU_NAME,
        total_vram_gb=8.0,
        torch_version="2.6.0+cu124",
        cuda_version="12.4",
    )
    report = gpu.describe(info)
    for expected in (LAPTOP_GPU_NAME, "8.0 GB", "2.6.0+cu124", "12.4"):
        assert expected in report
    assert len(report.splitlines()) > 1


def test_check_gpu_cli_prints_report_and_returns_zero(fake_laptop_gpu, capsys):
    exit_code = main(["check-gpu"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert LAPTOP_GPU_NAME in out
    assert "8.0 GB" in out
    assert torch.__version__ in out


def test_check_gpu_cli_passes_device_index(fake_laptop_gpu):
    assert main(["check-gpu", "--device-index", "1"]) == 0
    assert fake_laptop_gpu == [1]


def test_check_gpu_cli_without_cuda_returns_one_and_logs_error(no_cuda, caplog, capsys):
    with caplog.at_level(logging.ERROR):
        exit_code = main(["check-gpu"])
    assert exit_code == 1
    assert "--device cpu" in caplog.text
    assert capsys.readouterr().out == ""


@pytest.mark.gpu
@requires_real_cuda
def test_real_gpu_is_the_rtx_4070_laptop():
    info = gpu_module().require_cuda()
    assert "RTX 4070" in info.name
