"""Hardware-independent unit tests safe to run in CI without an Intel Iris Xe GPU."""

from pathlib import Path
import sys

import pytest
import torch

import torch_iris


def test_package_metadata_and_typing_marker() -> None:
    assert isinstance(torch_iris.__version__, str) and len(torch_iris.__version__) > 0
    pkg_dir = Path(torch_iris.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert Path(torch_iris._C.__file__).resolve().parent == pkg_dir
    assert torch.device("iris:0").type == "iris"


def test_device_validation_errors() -> None:
    assert torch_iris._device(None) == torch.device("iris:0")
    assert torch_iris._device(0) == torch.device("iris:0")
    assert torch_iris._device("iris") == torch.device("iris:0")
    assert torch_iris._device("iris:0") == torch.device("iris:0")
    with pytest.raises(ValueError):
        torch_iris._device(1)
    with pytest.raises(ValueError):
        torch_iris._device("cpu")
    with pytest.raises(ValueError):
        torch_iris.set_device("iris:1")


def test_fallback_toggle_and_stats_api() -> None:
    prev_enabled = torch_iris.is_cpu_fallback_enabled()
    prev_warn = torch_iris.is_fallback_warning_enabled()
    try:
        torch_iris.set_cpu_fallback_enabled(False)
        assert torch_iris.is_cpu_fallback_enabled() is False
        torch_iris.set_cpu_fallback_enabled(True)
        assert torch_iris.is_cpu_fallback_enabled() is True
        torch_iris.set_fallback_warning_enabled(False)
        assert torch_iris.is_fallback_warning_enabled() is False
        torch_iris.reset_fallback_stats()
        assert torch_iris.fallback_stats() == {}
    finally:
        torch_iris.set_cpu_fallback_enabled(prev_enabled)
        torch_iris.set_fallback_warning_enabled(prev_warn)


def test_quantize_and_linear_cpu_parity_and_validation() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    x = torch.randn(4, 64)
    bias = torch.randn(16)

    q8, sc8, zp8 = torch_iris.ops.quantize_weight_int8(w, group_size=32, symmetric=False)
    assert q8.dtype == torch.uint8 and q8.shape == (16, 64)
    y8 = torch_iris.ops.linear_int8(x, q8, sc8, zp8, bias, group_size=32)
    assert torch.allclose(y8, torch.nn.functional.linear(x, w, bias), atol=0.15, rtol=0.1)

    q4, sc4, zp4 = torch_iris.ops.quantize_weight_int4(w, group_size=32, symmetric=False)
    assert q4.dtype == torch.uint8 and q4.shape == (16, 32)
    y4 = torch_iris.ops.linear_int4(x, q4, sc4, zp4, bias, group_size=32)
    assert y4.shape == (4, 16) and torch.isfinite(y4).all()

    with pytest.raises(ValueError):
        torch_iris.ops.quantize_weight_int8(w, group_size=0)
    with pytest.raises(ValueError):
        torch_iris.ops.quantize_weight_int4(torch.randn(8, 3), group_size=2)
    with pytest.raises(ValueError):
        torch_iris.ops.linear_int8(x, q8, sc8, zp8, group_size=0)


def test_parity_run_adapters_is_resilient() -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "parity" / "run.py").is_file():
        pytest.skip("parity/run.py not present in test layout")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from parity.run import adapters

    rows = adapters()
    assert isinstance(rows, list)
