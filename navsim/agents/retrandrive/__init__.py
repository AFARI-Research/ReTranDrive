"""Lazy exports for retrandrive package.

Avoid importing heavy dependencies (e.g. diffusers) at package import time.
"""

from typing import TYPE_CHECKING, Any

__all__ = ["RetrandriveAgent", "RetrandriveModel"]

if TYPE_CHECKING:
    from .retrandrive_agent import RetrandriveAgent
    from .retrandrive_model import RetrandriveModel


def __getattr__(name: str) -> Any:
    if name == "RetrandriveAgent":
        from .retrandrive_agent import RetrandriveAgent

        return RetrandriveAgent
    if name == "RetrandriveModel":
        from .retrandrive_model import RetrandriveModel

        return RetrandriveModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
