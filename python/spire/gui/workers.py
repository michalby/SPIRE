"""Background work for the GUI (PORTING_PLAN.md §7 "Threading").

One :class:`SerialWorker` per role (projection, measurement, batch, export): a ``QThread`` that runs
submitted jobs one after another. Jobs get immutable parameter snapshots, so no state is shared with the
GUI thread; results and errors come back as queued signals and are handed to the callbacks there.
"""
from __future__ import annotations

import queue
import threading
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot


class Cancel:
    """A cancellation token: jobs check ``cancelled`` between steps."""

    def __init__(self) -> None:
        self._ev = threading.Event()

    def cancel(self) -> None:
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()


class _Runner(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str, object)

    def __init__(self, jobs: queue.Queue) -> None:
        super().__init__()
        self._jobs = jobs

    @Slot()
    def run(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                return
            jid, fn, args, kwargs = item
            try:
                res = fn(*args, **kwargs)
            except Exception as e:  # reported to the GUI, the worker keeps running
                self.failed.emit(jid, f"{type(e).__name__}: {e}", traceback.format_exc())
            else:
                self.finished.emit(jid, res)


class SerialWorker(QObject):
    """Runs jobs in submission order on its own thread. ``busy_changed(bool)`` follows the queue."""

    busy_changed = Signal(bool)

    def __init__(self, name: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.name = name
        self._jobs: queue.Queue = queue.Queue()
        self._callbacks: dict[int, tuple[Callable | None, Callable | None]] = {}
        self._next = 0
        self._thread = QThread()
        self._thread.setObjectName(f"spire-{name}")
        self._runner = _Runner(self._jobs)
        self._runner.moveToThread(self._thread)
        self._runner.finished.connect(self._on_finished)
        self._runner.failed.connect(self._on_failed)
        self._thread.started.connect(self._runner.run)
        self._thread.start()

    @property
    def busy(self) -> bool:
        return bool(self._callbacks)

    def submit(self, fn: Callable[..., Any], *args, on_done: Callable[[Any], None] | None = None,
               on_error: Callable[[str, str], None] | None = None, **kwargs) -> int:
        jid = self._next
        self._next += 1
        was_busy = self.busy
        self._callbacks[jid] = (on_done, on_error)
        self._jobs.put((jid, fn, args, kwargs))
        if not was_busy:
            self.busy_changed.emit(True)
        return jid

    def pending(self) -> int:
        return len(self._callbacks)

    def _pop(self, jid: int) -> tuple[Callable | None, Callable | None]:
        cbs = self._callbacks.pop(jid, (None, None))
        if not self._callbacks:
            self.busy_changed.emit(False)
        return cbs

    @Slot(int, object)
    def _on_finished(self, jid: int, res: object) -> None:
        on_done, _ = self._pop(jid)
        if on_done is not None:
            on_done(res)

    @Slot(int, str, object)
    def _on_failed(self, jid: int, msg: str, tb: object) -> None:
        _, on_error = self._pop(jid)
        if on_error is not None:
            on_error(msg, str(tb))

    def stop(self, wait_ms: int = 5000) -> None:
        self._jobs.put(None)
        self._thread.quit()
        self._thread.wait(wait_ms)


class Progress(QObject):
    """Thread-safe progress reporting: emit from the worker, receive in the GUI thread."""

    changed = Signal(int)
    message = Signal(str)
