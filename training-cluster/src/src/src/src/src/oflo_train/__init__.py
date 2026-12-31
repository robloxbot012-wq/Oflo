"""Offload (Oflo) hardware-agnostic containerized distributed training package."""

from __future__ import annotations

__version__ = "0.1.0"
PROTOCOL_VERSION = 1

DEFAULT_CONTROL_PORT = 29500
DEFAULT_DATA_PORT = 29510
DEFAULT_TELEMETRY_PORT = 29520
DEFAULT_COLLECTIVE_PORT = 29515

__all__ = [
    "__version__",
    "PROTOCOL_VERSION",
    "DEFAULT_CONTROL_PORT",
    "DEFAULT_DATA_PORT",
    "DEFAULT_TELEMETRY_PORT",
    "DEFAULT_COLLECTIVE_PORT",
]
