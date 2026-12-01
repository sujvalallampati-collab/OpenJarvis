"""Process-wide emergency stop for OpenJarvis action execution.

Stopping is immediate for new submissions and cancels work that is still queued.
Python cannot safely terminate a function that is already running in a thread;
the status therefore reports in-flight work as non-cancellable.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any


class EmergencyStopController:
    """Thread-safe stopped/running state shared by every tool executor."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stopped = False
        self._reason = ""
        self._cancel_callbacks: list[Callable[[], int]] = []

    def register_cancel_callback(self, callback: Callable[[], int]) -> None:
        with self._lock:
            if callback not in self._cancel_callbacks:
                self._cancel_callbacks.append(callback)

    def stop(self, reason: str = "Emergency stop requested") -> dict[str, Any]:
        with self._lock:
            self._stopped = True
            self._reason = str(reason)[:200]
            cancelled = 0
            for callback in tuple(self._cancel_callbacks):
                try:
                    cancelled += max(0, int(callback()))
                except Exception:
                    pass
            return {
                "stopped": True,
                "reason": self._reason,
                "cancelled_queued_actions": cancelled,
                "running_actions_cancelled": False,
            }

    def resume(self) -> None:
        """Resume only after an explicit user call to this method."""
        with self._lock:
            self._stopped = False
            self._reason = ""

    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "stopped": self._stopped,
                "reason": self._reason,
                "message": "STOPPED — new actions are blocked"
                if self._stopped
                else "Running",
            }

    def submit_if_running(self, submit: Callable[[], Any]) -> Any | None:
        """Atomically reject a submission if stop has already been requested."""
        with self._lock:
            if self._stopped:
                return None
            return submit()


EMERGENCY_STOP = EmergencyStopController()

__all__ = ["EMERGENCY_STOP", "EmergencyStopController"]
