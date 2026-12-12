"""A dependency-free progress bar on stderr, for the long loops over datasets and seeds.

On a terminal the bar is redrawn in place; elsewhere (a log file, ``tee``) each step is a line.
"""

from __future__ import annotations

import logging
import sys
import time

WIDTH = 30


def clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m{seconds % 60:02d}s"


_active: Progress | None = None  # the bar currently held on the last line of the terminal


class _BarAwareHandler(logging.StreamHandler):
    """Log to stderr without breaking the bar: clear its line, log, redraw it below the message."""

    def emit(self, record: logging.LogRecord) -> None:
        bar = _active
        if bar is not None:
            sys.stderr.write("\r\033[K")
        super().emit(record)
        if bar is not None:
            sys.stderr.write(bar.line)
            sys.stderr.flush()


def configure_logging() -> None:
    """INFO logging to stderr that cooperates with :class:`Progress`."""
    handler = _BarAwareHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


class Progress:
    """``total`` steps; call :meth:`step` after each one, with what has just finished.

    ``skip`` counts steps that will not run (a skipped dataset) so the bar still reaches 100%.
    """

    def __init__(self, total: int, label: str = "") -> None:
        self.total, self.label, self.done = total, label, 0
        self.started = time.monotonic()
        self.live = sys.stderr.isatty()
        if total:
            self._draw("starting")

    def step(self, what: str = "", count: int = 1) -> None:
        self.done = min(self.done + count, self.total)
        self._draw(what)

    skip = step

    def _draw(self, what: str) -> None:
        filled = WIDTH * self.done // self.total if self.total else WIDTH
        elapsed = time.monotonic() - self.started
        eta = f", ETA {clock(elapsed / self.done * (self.total - self.done))}" if self.done else ""
        percent = 100 * self.done // max(self.total, 1)
        line = (
            f"{self.label} [{'█' * filled}{'░' * (WIDTH - filled)}] {self.done}/{self.total} "
            f"({percent}%) {clock(elapsed)} elapsed{eta} · {what}"
        ).strip()
        global _active
        self.line = line
        if self.live:
            finished = self.done >= self.total
            sys.stderr.write(f"\r\033[K{line}" + ("\n" if finished else ""))
            _active = None if finished else self
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()
