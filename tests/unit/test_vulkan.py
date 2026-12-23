import logging
import platform
import sys
import types
from unittest.mock import MagicMock, patch

import torch

from audio_separator.separator import Separator


def _run_setup(use_vulkan, vulkan_installed, vulkan_device=True, cuda=False, vulkan_error=None):
    sep = Separator(info_only=True)
    sep.use_vulkan = use_vulkan

    fake_torchvulkan = types.ModuleType("torchvulkan")

    def is_available():
        if vulkan_error is not None:
            raise vulkan_error
        return vulkan_device

    fake_torchvulkan.is_available = is_available
    fake_torchvulkan.get_device_name = lambda: "Test GPU"

    def fake_dist(name):
        if name == "torchvulkan" and vulkan_installed:
            return MagicMock()
        return None

    with patch.object(sep, "get_package_distribution", side_effect=fake_dist), \
         patch.dict(sys.modules, {"torchvulkan": fake_torchvulkan}), \
         patch("torch.cuda.is_available", return_value=cuda), \
         patch("torch.backends.mps.is_available", return_value=False), \
         patch("audio_separator.separator.separator.ort.get_available_providers", return_value=["CPUExecutionProvider"]):
        sep.setup_torch_device(platform.uname())
    return sep


def test_vulkan_used_when_enabled():
    sep = _run_setup(use_vulkan=True, vulkan_installed=True)
    assert sep.torch_device == torch.device("vulkan")
    assert sep.onnx_execution_provider == ["CPUExecutionProvider"]


def test_vulkan_takes_precedence_over_cuda_when_requested():
    sep = _run_setup(use_vulkan=True, vulkan_installed=True, cuda=True)
    assert sep.torch_device == torch.device("vulkan")


def test_vulkan_not_used_unless_enabled():
    sep = _run_setup(use_vulkan=False, vulkan_installed=True)
    assert sep.torch_device == torch.device("cpu")


def test_vulkan_falls_back_to_cpu_when_not_installed(caplog):
    with caplog.at_level(logging.WARNING):
        sep = _run_setup(use_vulkan=True, vulkan_installed=False)
    assert sep.torch_device == torch.device("cpu")
    assert any("torchvulkan is not installed" in r.message for r in caplog.records)


def test_vulkan_falls_back_to_cpu_without_a_device(caplog):
    with caplog.at_level(logging.WARNING):
        sep = _run_setup(use_vulkan=True, vulkan_installed=True, vulkan_device=False)
    assert sep.torch_device == torch.device("cpu")
    assert any("found no Vulkan device" in r.message for r in caplog.records)


def test_vulkan_falls_back_to_cpu_when_torchvulkan_fails_to_load(caplog):
    with caplog.at_level(logging.WARNING):
        sep = _run_setup(use_vulkan=True, vulkan_installed=True, vulkan_error=ImportError("undefined symbol"))
    assert sep.torch_device == torch.device("cpu")
    assert any("torchvulkan failed to load" in r.message for r in caplog.records)
