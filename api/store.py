import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ipl_core.artifacts import Bundle, load_bundle, model_file_hash

log = logging.getLogger(__name__)


class ArtifactStore:
    """Holds one Bundle; reloads it when the model files change, never serving a half-loaded one."""

    def __init__(self, root: Path, check_interval_s: float = 60.0, clock=time.monotonic):
        self._root = Path(root)
        self._interval = check_interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._bundle = load_bundle(self._root)
        self._hash = model_file_hash(self._root)
        self.loaded_at = datetime.now(timezone.utc)
        self._last_check = clock()

    @property
    def hash(self) -> str:
        return self._hash

    def get(self) -> Bundle:
        with self._lock:
            if self._clock() - self._last_check >= self._interval:
                self._last_check = self._clock()
                self._maybe_reload()
            return self._bundle

    def _maybe_reload(self) -> None:
        try:
            h = model_file_hash(self._root)
            if h == self._hash:
                return
            new = load_bundle(self._root)  # fully built before the swap
        except Exception:
            # Keep the old bundle and old hash so the next interval retries.
            log.exception("artifact reload failed; serving previous bundle")
            return
        self._bundle, self._hash = new, h
        self.loaded_at = datetime.now(timezone.utc)
