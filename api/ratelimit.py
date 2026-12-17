import math
import threading
import time

from fastapi import HTTPException, Request


class RateLimiter:
    """Token bucket per caller key: `per_minute` tokens, refilled continuously."""

    PRUNE_EVERY = 256  # calls between sweeps

    def __init__(self, per_minute: int, clock=time.monotonic):
        self._cap = float(per_minute)
        self._rate = per_minute / 60.0
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_seen)
        self._calls = 0

    def _tokens(self, key: str, now: float) -> float:
        tokens, last = self._buckets.get(key, (self._cap, now))
        return min(self._cap, tokens + (now - last) * self._rate)

    def allow(self, key: str) -> bool:
        with self._lock:
            now = self._clock()
            self._calls += 1
            if self._calls % self.PRUNE_EVERY == 0:
                self._prune(now)
            tokens = self._tokens(key, now)
            ok = tokens >= 1.0
            self._buckets[key] = (tokens - 1.0 if ok else tokens, now)
            return ok

    def retry_after(self, key: str) -> int:
        """Whole seconds until `key` has a token again."""
        with self._lock:
            missing = 1.0 - self._tokens(key, self._clock())
        return max(1, math.ceil(missing / self._rate)) if missing > 0 else 1

    def _prune(self, now: float) -> None:
        # A full bucket carries no state, so dropping idle ones keeps memory bounded by active callers.
        self._buckets = {k: v for k, v in self._buckets.items() if self._tokens(k, now) < self._cap}


def client_key(request: Request) -> str:
    # ponytail: CF-Connecting-IP is trusted only because uvicorn binds 127.0.0.1 behind the Cloudflare
    # tunnel, so only Cloudflare can set it. If the API is ever exposed directly, drop the header.
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "unknown")


def rate_limit(request: Request) -> None:
    limiter: RateLimiter = request.app.state.limiter
    key = client_key(request)
    if not limiter.allow(key):
        raise HTTPException(429, "Too many requests. Slow down and try again.",
                            headers={"Retry-After": str(limiter.retry_after(key))})
