"""Generation-provider adapters with explicit audit contracts."""

from src.backends.tinker import TinkerBackend, TinkerBackendError

__all__ = ["TinkerBackend", "TinkerBackendError"]
