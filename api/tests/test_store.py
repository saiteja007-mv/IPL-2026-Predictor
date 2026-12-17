import shutil

from api.store import ArtifactStore
from api.tests.conftest import FIX


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def bump(path, t):
    import os
    os.utime(path, ns=(t, t))


def _copy(tmp_path):
    dst = tmp_path / "root"
    shutil.copytree(FIX, dst)
    return dst


def test_store_reloads_when_hash_changes(tmp_path):
    root, clock = _copy(tmp_path), Clock()
    s = ArtifactStore(root, check_interval_s=60, clock=clock)
    first = s.get()
    bump(root / "Models/xgb_model.pkl", 1_000_000_000_000_000_000)
    clock.advance(61)
    assert s.get() is not first


def test_store_does_not_check_before_interval(tmp_path):
    root, clock = _copy(tmp_path), Clock()
    s = ArtifactStore(root, check_interval_s=60, clock=clock)
    first = s.get()
    bump(root / "Models/xgb_model.pkl", 1_000_000_000_000_000_000)
    clock.advance(10)
    assert s.get() is first


def test_store_keeps_old_bundle_when_reload_fails(tmp_path):
    root, clock = _copy(tmp_path), Clock()
    model = root / "Models/xgb_model.pkl"
    good = model.read_bytes()
    s = ArtifactStore(root, clock=clock)
    first = s.get()
    model.write_bytes(b"half-written")
    bump(model, 1_000_000_000_000_000_001)
    clock.advance(61)
    assert s.get() is first
    model.write_bytes(good)
    bump(model, 1_000_000_000_000_000_002)
    clock.advance(61)
    assert s.get() is not first
