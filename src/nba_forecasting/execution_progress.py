"""Elapsed time and heartbeat reporting for synchronous pipeline stages."""

from contextlib import contextmanager
from datetime import timedelta
import logging
from threading import Event, Thread
from time import monotonic

LOG = logging.getLogger(__name__)


def _elapsed(start):
    return str(timedelta(seconds=int(monotonic() - start)))


class StageProgress:
    """Report real completed stages; heartbeat indicates activity, not work completion."""

    def __init__(self, total, *, heartbeat_seconds=15):
        if type(total) is not int or total < 1 or heartbeat_seconds <= 0:
            raise ValueError("Positive stage count and heartbeat interval required")
        self.total = total
        self.heartbeat_seconds = heartbeat_seconds
        self.completed = 0
        self.started = monotonic()

    @contextmanager
    def stage(self, name):
        if self.completed >= self.total:
            raise ValueError("Stage inventory exceeded")
        index = self.completed + 1
        started = monotonic()
        stop = Event()

        def report(status):
            LOG.info(
                "[%s] Stage %d/%d | %s | completed %d/%d | stage elapsed %s | total elapsed %s",
                status,
                index,
                self.total,
                name,
                self.completed,
                self.total,
                _elapsed(started),
                _elapsed(self.started),
            )

        def heartbeat():
            while not stop.wait(self.heartbeat_seconds):
                report("HEARTBEAT")

        report("RUN")
        thread = Thread(target=heartbeat, name="pipeline-heartbeat", daemon=True)
        thread.start()
        try:
            yield
        except BaseException:
            stop.set()
            thread.join()
            report("FAIL")
            raise
        else:
            stop.set()
            thread.join()
            self.completed += 1
            report("PASS")
