"""Graceful stop at a committed intake boundary."""

from __future__ import annotations

import signal
import sys
from typing import Any


class _Interrupts:
    """Ctrl-C asks a run to stop at the next moment, so no moment is cut in half and Cliste's mind
    is saved whole. A second Ctrl-C raises KeyboardInterrupt at once."""

    def __init__(self) -> None:
        self.asked = False
        self._installed = False
        self._previous: Any = None

    def _handler(self, signum: int, frame: object) -> None:
        if self.asked:
            raise KeyboardInterrupt
        self.asked = True
        print("cliste: stopping after this moment (Ctrl-C again to stop at once)", file=sys.stderr)

    def __enter__(self) -> _Interrupts:
        try:
            self._previous = signal.signal(signal.SIGINT, self._handler)
            self._installed = True
        except ValueError:  # not the main thread: the default handling stays
            self._installed = False
        return self

    def __exit__(self, *exc: object) -> None:
        if self._installed:  # a handler set from C reads back as None: put Python default back
            signal.signal(
                signal.SIGINT,
                signal.default_int_handler if self._previous is None else self._previous,
            )
