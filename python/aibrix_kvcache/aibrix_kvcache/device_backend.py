import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Generator, Optional

import torch


@dataclass(frozen=True)
class DeviceBackend:
    name: str
    module: Any

    @property
    def available(self) -> bool:
        checker = getattr(self.module, "is_available", None)
        return bool(checker and checker())

    @property
    def device_type(self) -> str:
        return self.name

    def current_device(self) -> int:
        return int(self.module.current_device())

    def device_count(self) -> int:
        return int(self.module.device_count())

    def make_event(self, *, enable_timing: bool = False) -> Any:
        return self.module.Event(enable_timing=enable_timing)

    def make_stream(self) -> Any:
        return self.module.Stream()

    def current_stream(self) -> Any:
        return self.module.current_stream()

    @contextmanager
    def stream_context(self, stream: Any) -> Generator[None, None, None]:
        with self.module.stream(stream):
            yield


def _resolve_backend() -> DeviceBackend:
    target = os.getenv("AIBRIX_TARGET_DEVICE", "").strip().lower()
    if target in ("", "cuda"):
        return DeviceBackend(name="cuda", module=torch.cuda)
    if target == "musa":
        musa_module = getattr(torch, "musa", None)
        if musa_module is None:
            raise RuntimeError(
                "AIBRIX_TARGET_DEVICE=musa is set but torch.musa is unavailable."
            )
        return DeviceBackend(name="musa", module=musa_module)
    if target == "rocm":
        return DeviceBackend(name="cuda", module=torch.cuda)
    if target == "cpu":
        return DeviceBackend(name="cpu", module=None)
    raise ValueError(
        f"Unsupported AIBRIX_TARGET_DEVICE={target}. "
        "Expected one of: cuda, musa, rocm, cpu."
    )


def get_device_backend() -> Optional[DeviceBackend]:
    backend = _resolve_backend()
    if backend.name == "cpu":
        return None
    return backend


def get_default_device_string() -> str:
    backend = get_device_backend()
    if backend is None or not backend.available:
        return "cpu"
    return backend.device_type
