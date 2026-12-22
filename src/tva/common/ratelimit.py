"""Token-bucket rate limiter + a hard budget cap for paid API calls."""

import threading
import time


class TokenBucket:
    """Allow `rate` calls/sec on average; acquire() blocks until a token frees."""

    def __init__(self, rate, capacity=None):
        self.rate = float(rate)
        self.capacity = float(capacity if capacity else rate)
        self._tokens = self.capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, n=1):
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity,
                                   self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= n:
                    self._tokens -= n
                    return
                wait = (n - self._tokens) / self.rate
            time.sleep(wait)


class Budget:
    """Hard cap on total paid calls. take() returns False once exhausted."""

    def __init__(self, max_calls=None):
        self.max_calls = max_calls
        self._used = 0
        self._lock = threading.Lock()

    def take(self):
        with self._lock:
            if self.max_calls is not None and self._used >= self.max_calls:
                return False
            self._used += 1
            return True

    @property
    def used(self):
        return self._used
