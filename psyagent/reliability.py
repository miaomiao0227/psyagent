"""Small synchronous circuit breaker. Retry only explicitly transient errors."""
from __future__ import annotations
import time


class CircuitOpen(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(self, threshold=2, cooldown=30, clock=time.monotonic):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures, self.opened_at = 0, None

    def call(self, fn, *, retries=0, transient=(TimeoutError, ConnectionError), sleeper=time.sleep):
        if self.opened_at is not None:
            if self.clock()-self.opened_at < self.cooldown:
                raise CircuitOpen('circuit open; await cooldown')
            # A single synchronous half-open probe. Instances are scoped to a job.
        for attempt in range(retries+1):
            try:
                result = fn()
                self.failures, self.opened_at = 0, None
                return result
            except transient:
                self.failures += 1
                if self.failures >= self.threshold:
                    self.opened_at = self.clock()
                    raise
                if attempt == retries:
                    raise
                sleeper(min(.1*2**attempt, 1))
