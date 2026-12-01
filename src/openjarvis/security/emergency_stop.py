"""Shared emergency stop for OpenJarvis action execution.

A durable marker in the OpenJarvis home directory synchronizes local CLI,
server, and desktop processes. Queued work is cancelled by registered runners.
Cooperative actions receive a cancellation event; registered child processes
are terminated and killed if they do not exit. Python cannot safely force-kill
arbitrary running thread code.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class EmergencyStopController:
    """Thread-safe stop state shared across local OpenJarvis processes."""

    def __init__(self, state_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._local_stopped = False
        self._reason = ""
        self._cancel_callbacks: list[Callable[[], int]] = []
        self._actions: dict[str, tuple[str, threading.Event]] = {}
        self._processes: dict[str, Any] = {}
        self._thread_action = threading.local()
        self._state_path = Path(state_path) if state_path is not None else None
        self._sharing_error = ""
        self._observed_shared_stopped = False
        self._watcher_thread: threading.Thread | None = None

    def _path(self) -> Path:
        if self._state_path is None:
            from openjarvis.core.paths import get_config_dir

            self._state_path = get_config_dir() / "safe-mode.stop"
        return self._state_path

    def _shared_reason(self) -> str | None:
        try:
            payload = json.loads(self._path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._sharing_error = ""
            return None
        except Exception as exc:
            # An unreadable marker must fail closed, not silently resume work.
            self._sharing_error = str(exc)[:200]
            return "Emergency stop state could not be verified"
        if isinstance(payload, dict):
            reason = payload.get("reason")
            return str(reason)[:200] if reason else "Emergency stop is active"
        return "Emergency stop is active"

    def _write_shared_stop(self, reason: str) -> None:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"reason": reason, "pid": os.getpid()})
        fd, temp_name = tempfile.mkstemp(prefix=".safe-mode-stop-", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
            self._sharing_error = ""
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass

    def _ensure_watcher_locked(self) -> None:
        if self._watcher_thread is not None and self._watcher_thread.is_alive():
            return
        self._watcher_thread = threading.Thread(
            target=self._watch_shared_stop,
            name="openjarvis-shared-stop-watch",
            daemon=True,
        )
        self._watcher_thread.start()

    def _watch_shared_stop(self) -> None:
        while True:
            callbacks: tuple[Callable[[], int], ...] = ()
            processes: tuple[Any, ...] = ()
            with self._lock:
                shared_reason = self._shared_reason()
                if shared_reason and not self._observed_shared_stopped:
                    self._observed_shared_stopped = True
                    for _, event in self._actions.values():
                        event.set()
                    callbacks = tuple(self._cancel_callbacks)
                    processes = tuple(self._processes.values())
                elif not shared_reason:
                    self._observed_shared_stopped = False

                for process_id, process in tuple(self._processes.items()):
                    try:
                        if process.poll() is not None:
                            self._processes.pop(process_id, None)
                    except Exception:
                        pass

                if not self._actions and not self._processes:
                    self._watcher_thread = None
                    return

            for callback in callbacks:
                try:
                    callback()
                except Exception:
                    pass
            for process in processes:
                self._terminate_process(process)
            threading.Event().wait(0.05)

    def register_cancel_callback(self, callback: Callable[[], int]) -> None:
        with self._lock:
            if callback not in self._cancel_callbacks:
                self._cancel_callbacks.append(callback)

    def unregister_cancel_callback(self, callback: Callable[[], int]) -> None:
        with self._lock:
            try:
                self._cancel_callbacks.remove(callback)
            except ValueError:
                pass

    def register_running_action(self, label: str = "action") -> str | None:
        """Register work and return its cooperative cancellation token ID."""
        with self._lock:
            if self.is_stopped():
                return None
            token_id = uuid.uuid4().hex
            self._actions[token_id] = (str(label)[:120], threading.Event())
            self._ensure_watcher_locked()
            return token_id

    def unregister_running_action(self, token_id: str) -> None:
        with self._lock:
            self._actions.pop(token_id, None)

    def current_action_cancelled(self) -> bool:
        """Return whether this thread's current action should stop cooperatively."""
        token_id = getattr(self._thread_action, "token_id", None)
        if token_id is None:
            return self.is_stopped()
        with self._lock:
            entry = self._actions.get(token_id)
            return entry[1].is_set() if entry else True

    @contextmanager
    def action(self, label: str = "action") -> Iterator[threading.Event]:
        """Run with a cancellation event that the action can check."""
        token_id = self.register_running_action(label)
        if token_id is None:
            raise RuntimeError("Safe Mode emergency stop is active")
        with self._lock:
            event = self._actions[token_id][1]
        previous = getattr(self._thread_action, "token_id", None)
        self._thread_action.token_id = token_id
        try:
            yield event
        finally:
            if previous is None:
                try:
                    del self._thread_action.token_id
                except AttributeError:
                    pass
            else:
                self._thread_action.token_id = previous
            self.unregister_running_action(token_id)

    def start_process(self, *args: Any, **kwargs: Any) -> tuple[Any, str]:
        """Atomically start and register a subprocess so stop can terminate it."""
        with self._lock:
            if self.is_stopped():
                raise RuntimeError("Safe Mode emergency stop is active")
            process = subprocess.Popen(*args, **kwargs)
            process_id = uuid.uuid4().hex
            self._processes[process_id] = process
            self._ensure_watcher_locked()
            return process, process_id

    def unregister_process(self, process_id: str) -> None:
        with self._lock:
            self._processes.pop(process_id, None)

    @staticmethod
    def _terminate_process(process: Any) -> bool:
        try:
            if process.poll() is not None:
                return False
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    return False
            else:
                process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif process.poll() is None:
                    process.kill()
                process.wait(timeout=0.5)
            return True
        except Exception:
            try:
                if process.poll() is None:
                    process.kill()
                    return True
            except Exception:
                pass
            return False

    def stop(self, reason: str = "Emergency stop requested") -> dict[str, Any]:
        with self._lock:
            self._reason = str(reason)[:200]
            self._local_stopped = False
            try:
                self._write_shared_stop(self._reason)
                self._observed_shared_stopped = True
            except Exception as exc:
                # Local execution stays stopped even if shared storage failed.
                self._local_stopped = True
                self._sharing_error = str(exc)[:200]
                self._observed_shared_stopped = True
            for _, event in self._actions.values():
                event.set()
            callbacks = tuple(self._cancel_callbacks)
            processes = tuple(self._processes.values())
            cooperative_requested = len(self._actions)

        cancelled = 0
        for callback in callbacks:
            try:
                cancelled += max(0, int(callback()))
            except Exception:
                pass
        terminated = sum(self._terminate_process(proc) for proc in processes)
        return {
            "stopped": True,
            "reason": self.status()["reason"],
            "cancelled_queued_actions": cancelled,
            "running_actions_cancelled": False,
            "cooperative_cancellations_requested": cooperative_requested,
            "subprocesses_terminated": terminated,
            "shared": not bool(self._sharing_error),
            "sharing_error": self._sharing_error,
        }

    def resume(self) -> None:
        """Resume only after a deliberate caller removes the shared marker."""
        with self._lock:
            try:
                self._path().unlink(missing_ok=True)
                self._sharing_error = ""
                self._local_stopped = False
                self._reason = ""
                self._observed_shared_stopped = False
            except Exception as exc:
                self._sharing_error = str(exc)[:200]
                self._local_stopped = True

    def is_stopped(self) -> bool:
        with self._lock:
            return self._local_stopped or self._shared_reason() is not None

    def status(self) -> dict[str, Any]:
        with self._lock:
            shared_reason = self._shared_reason()
            stopped = self._local_stopped or shared_reason is not None
            reason = (
                shared_reason
                or (self._reason if self._local_stopped else "")
            )
            return {
                "stopped": stopped,
                "reason": reason,
                "message": "STOPPED — new actions are blocked"
                if stopped
                else "Running",
                "shared": not bool(self._sharing_error),
                "sharing_error": self._sharing_error,
                "running_actions": len(self._actions),
                "tracked_subprocesses": sum(
                    1 for process in self._processes.values()
                    if process.poll() is None
                ),
            }

    def submit_if_running(self, submit: Callable[[], Any]) -> Any | None:
        """Atomically reject a submission when the shared stop marker exists."""
        with self._lock:
            if self.is_stopped():
                return None
            return submit()


def run_managed_subprocess(
    *args: Any,
    input: str | bytes | None = None,
    capture_output: bool = False,
    timeout: float | None = None,
    check: bool = False,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess that the emergency stop can terminate safely."""
    if input is not None and kwargs.get("stdin") is not None:
        raise ValueError("stdin and input arguments may not both be used")
    if capture_output and (
        kwargs.get("stdout") is not None
        or kwargs.get("stderr") is not None
    ):
        raise ValueError(
            "stdout and stderr arguments may not be used with capture_output"
        )
    if capture_output:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    kwargs.setdefault("start_new_session", os.name == "posix")
    process, process_id = EMERGENCY_STOP.start_process(*args, **kwargs)
    try:
        stdout, stderr = process.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        EMERGENCY_STOP._terminate_process(process)
        stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(
            process.args, timeout, output=stdout, stderr=stderr
        ) from None
    finally:
        EMERGENCY_STOP.unregister_process(process_id)
    result = subprocess.CompletedProcess(
        process.args, process.returncode, stdout, stderr
    )
    if check and result.returncode:
        raise subprocess.CalledProcessError(
            result.returncode, result.args, output=result.stdout, stderr=result.stderr
        )
    return result


EMERGENCY_STOP = EmergencyStopController()

__all__ = [
    "EMERGENCY_STOP",
    "EmergencyStopController",
    "run_managed_subprocess",
]
