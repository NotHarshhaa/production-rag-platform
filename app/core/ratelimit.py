"""Thread-safe sliding-window rate limiting shared by the IP limiter and
per-API-key quotas.

Each limiter instance tracks one limit; callers keep a map of limit -> key
state so limits can differ per client (see app/api/auth.py).
"""

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    """Sliding-window counter: at most ``limit`` events per ``window_seconds``.

    One instance can track many subjects (IPs or API keys); each subject gets
    its own event deque. ``limit <= 0`` disables limiting.
    """

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()
        self._ops = 0

    def allow(self, subject: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        window_start = now - self.window_seconds
        with self._lock:
            self._ops += 1
            if self._ops >= 500 or len(self._hits) > 1000:
                self._prune(window_start)
                self._ops = 0
            hits = self._hits.setdefault(
                subject, deque(maxlen=max(1, self.limit))
            )
            while hits and hits[0] < window_start:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True

    def _prune(self, window_start: float) -> None:
        expired = [
            key
            for key, hits in self._hits.items()
            if not hits or hits[-1] < window_start
        ]
        for key in expired:
            del self._hits[key]

    def clear(self, subject: str | None = None) -> None:
        with self._lock:
            if subject is None:
                self._hits.clear()
            else:
                self._hits.pop(subject, None)
