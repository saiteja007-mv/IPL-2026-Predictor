import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ipl_core.artifacts import Bundle, bundle_file_hash, load_bundle

log = logging.getLogger(__name__)


class ArtifactStore:
    """Holds one Bundle; reloads it when the model files change, never serving a half-loaded one."""

    def __init__(self, root: Path, check_interval_s: float = 60.0, clock=time.monotonic):
        self._root = Path(root)
        self._interval = check_interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._bundle = load_bundle(self._root)
        self._hash = bundle_file_hash(self._root)
        self.loaded_at = datetime.now(timezone.utc)
        self._last_check = clock()
        self._reloading = False

    @property
    def hash(self) -> str:
        return self._hash

    def get(self) -> Bundle:
        with self._lock:
            now = self._clock()
            if self._reloading or now - self._last_check < self._interval:
                return self._bundle
            self._reloading = True
            self._last_check = now
        try:
            self._maybe_reload()
        finally:
            with self._lock:
                self._reloading = False
        return self._bundle

    def _maybe_reload(self) -> None:
        # The load runs outside the lock so concurrent get() calls keep serving the old bundle.
        # ponytail: old and new bundles are both resident during a load; ceiling is 2x bundle RSS.
        try:
            before = bundle_file_hash(self._root)
            if before == self._hash:
                return
            new = load_bundle(self._root)
            if bundle_file_hash(self._root) != before:
                log.warning("artifacts changed during reload; discarding, retrying next interval")
                return
        except Exception:
            # Keep the old bundle and old hash so the next interval retries.
            log.exception("artifact reload failed; serving previous bundle")
            return
        with self._lock:
            self._bundle, self._hash = new, before
            self.loaded_at = datetime.now(timezone.utc)
