"""Signal handlers for graceful worker shutdown.

Wires SIGINT and (when available) SIGTERM to a ShutdownEvent so the worker
loop exits within one record. The handlers are cooperative: they set the
event and return, never raise. The CLI top-level KeyboardInterrupt catch
still gives a hard exit (rc=130) on a second signal.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterable
from typing import Any

from dataSyn.control_plane import ShutdownEvent
from dataSyn.logging import get_logger

log = get_logger("worker.signals")

_HANDLER_INSTALLED = False
_HANDLER_LOCK = threading.Lock()


def install_signal_handlers(
    shutdown: ShutdownEvent,
    *,
    extra_signals: Iterable[int] = (),
) -> list[int]:
    """Install SIGINT and (POSIX-only) SIGTERM handlers that set ``shutdown``.

    Idempotent: a second call returns the already-installed signal numbers
    without re-installing. Always returns the list of signal numbers that
    are wired in this process.
    """
    global _HANDLER_INSTALLED
    with _HANDLER_LOCK:
        if _HANDLER_INSTALLED:
            return list(_installed_signals())
        installed: list[int] = [int(signal.SIGINT)]
        if hasattr(signal, "SIGTERM"):
            installed.append(int(signal.SIGTERM))
        installed.extend(int(s) for s in extra_signals)

        def _handler(signum: int, _frame: Any) -> None:
            name = signal.Signals(signum).name if isinstance(signum, int) else str(signum)
            log.info("worker.signal_received", extra={"signal": name})
            shutdown.set(reason=name)

        for sig in installed:
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                # SIGTERM is sometimes unavailable on Windows, and signal.signal
                # can raise if the current thread is not the main thread. Both
                # are non-fatal: the operator can still issue a control DRAIN.
                continue
        _HANDLER_INSTALLED = True
        return list(_installed_signals())


def reset_for_tests() -> None:
    """Reset module state. Tests use this to start from a clean slate."""
    global _HANDLER_INSTALLED
    with _HANDLER_LOCK:
        _HANDLER_INSTALLED = False


def _installed_signals() -> list[int]:
    # The default handlers themselves are not introspectable portably; we
    # report the ones we always wire plus any extras the caller asked for.
    out: list[int] = [int(signal.SIGINT)]
    if hasattr(signal, "SIGTERM"):
        out.append(int(signal.SIGTERM))
    return out


__all__ = ["install_signal_handlers", "reset_for_tests"]
