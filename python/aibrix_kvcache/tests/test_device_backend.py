import pytest
import torch

from aibrix_kvcache import device_backend


def test_default_backend_is_cuda(monkeypatch):
    monkeypatch.delenv("AIBRIX_TARGET_DEVICE", raising=False)
    backend = device_backend.get_device_backend()
    assert backend is not None
    assert backend.name == "cuda"


def test_cpu_target_returns_none(monkeypatch):
    monkeypatch.setenv("AIBRIX_TARGET_DEVICE", "cpu")
    assert device_backend.get_device_backend() is None
    assert device_backend.get_default_device_string() == "cpu"


def test_musa_target_uses_torch_musa(monkeypatch):
    class _FakeMusa:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 2

        @staticmethod
        def current_device():
            return 1

    monkeypatch.setenv("AIBRIX_TARGET_DEVICE", "musa")
    monkeypatch.setattr(torch, "musa", _FakeMusa, raising=False)

    backend = device_backend.get_device_backend()
    assert backend is not None
    assert backend.name == "musa"
    assert backend.device_count() == 2
    assert backend.current_device() == 1
    assert device_backend.get_default_device_string() == "musa"


def test_musa_target_without_torch_musa_raises(monkeypatch):
    monkeypatch.setenv("AIBRIX_TARGET_DEVICE", "musa")
    monkeypatch.setattr(torch, "musa", None, raising=False)
    with pytest.raises(RuntimeError):
        device_backend.get_device_backend()


def test_invalid_target_raises(monkeypatch):
    monkeypatch.setenv("AIBRIX_TARGET_DEVICE", "invalid")
    with pytest.raises(ValueError):
        device_backend.get_device_backend()
