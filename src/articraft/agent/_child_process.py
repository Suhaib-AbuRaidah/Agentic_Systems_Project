"""Environment hygiene and cross-platform stopping for processes that run model-authored code."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from typing import Any

IS_WINDOWS = os.name == "nt"

# Windows job objects by root pid. A job holds every process the root starts,
# including children whose parent already exited, so stopping the job is the
# Windows counterpart of signalling a POSIX process group.
_JOBS: dict[int, int] = {}


def child_environment() -> dict[str, str]:
    """Copy the host environment without API credentials.

    This keeps model-authored code from receiving provider credentials by
    default. It is hygiene, not isolation: child processes still run with the
    user's OS identity and inherit the remaining environment.
    """
    return {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}


def new_process_group() -> dict[str, Any]:
    """Popen keyword arguments that put a child in its own process group.

    POSIX uses a new session so the whole group can be signalled. On Windows,
    call ``track_process_tree`` after the spawn so the tree can be stopped.
    """
    if IS_WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def track_process_tree(pid: int | None) -> None:
    """On Windows, put ``pid`` in a job so its descendants can be stopped with it."""
    if pid is None or sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return
    process = kernel32.OpenProcess(0x0101, False, pid)  # PROCESS_TERMINATE | PROCESS_SET_QUOTA
    assigned = bool(process) and kernel32.AssignProcessToJobObject(job, process)
    if process:
        kernel32.CloseHandle(process)
    if assigned:
        _JOBS[pid] = job
    else:
        kernel32.CloseHandle(job)


def stop_process_tree(pid: int | None, *, force: bool = True) -> None:
    """Stop a child and its descendants; a process that already exited is ignored.

    POSIX sends SIGKILL (or SIGTERM when ``force`` is false) to the child's
    process group. Windows terminates the child's job when it was tracked and
    otherwise runs ``taskkill /T /F`` on the live tree.
    """
    if pid is None:
        return
    if sys.platform == "win32":
        job = _JOBS.pop(pid, None)
        if job is not None:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.TerminateJobObject.argtypes = (ctypes.c_void_p, ctypes.c_uint)
            kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
            kernel32.TerminateJobObject(job, 1)
            kernel32.CloseHandle(job)
            return
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def release_process_tree(pid: int | None) -> None:
    """Forget a tracked Windows job after a normal exit, leaving its processes alone."""
    if pid is None or sys.platform != "win32":
        return
    job = _JOBS.pop(pid, None)
    if job is not None:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle(job)


def interrupt_process_tree(pid: int | None) -> None:
    """Deliver Ctrl-C: SIGINT to the POSIX process group, a tree stop on Windows."""
    if pid is None:
        return
    if IS_WINDOWS:
        stop_process_tree(pid)
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGINT)
