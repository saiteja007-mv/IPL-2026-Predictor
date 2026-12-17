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
    bump(model, 1_000_000_000_000_001_000)
    clock.advance(61)
    assert s.get() is first
    model.write_bytes(good)
    bump(model, 1_000_000_000_000_002_000)
    clock.advance(61)
    assert s.get() is not first


def test_store_discards_torn_reload(tmp_path, monkeypatch):
    import api.store as store_mod

    root, clock = _copy(tmp_path), Clock()
    model = root / "Models/xgb_model.pkl"
    s = ArtifactStore(root, clock=clock)
    first = s.get()
    real, calls = store_mod.load_bundle, []

    def torn(r):
        b = real(r)
        if not calls:  # nightly write lands mid-load, first attempt only
            bump(model, 1_000_000_000_000_005_000)
        calls.append(1)
        return b

    monkeypatch.setattr(store_mod, "load_bundle", torn)
    bump(model, 1_000_000_000_000_004_000)
    clock.advance(61)
    assert s.get() is first
    clock.advance(61)
    assert s.get() is not first


def test_get_does_not_block_during_reload(tmp_path, monkeypatch):
    import threading
    import time

    import api.store as store_mod

    root, clock = _copy(tmp_path), Clock()
    s = ArtifactStore(root, clock=clock)
    first = s.get()
    real = store_mod.load_bundle
    entered, release = threading.Event(), threading.Event()

    def slow(r):
        entered.set()
        release.wait(5)
        return real(r)

    monkeypatch.setattr(store_mod, "load_bundle", slow)
    bump(root / "Models/xgb_model.pkl", 1_000_000_000_000_006_000)
    clock.advance(61)
    t = threading.Thread(target=s.get)
    t.start()
    assert entered.wait(5)
    t0 = time.monotonic()
    assert s.get() is first
    assert time.monotonic() - t0 < 0.5
    release.set()
    t.join()
    assert s.get() is not first


def test_store_reloads_on_data_only_change(tmp_path):
    root, clock = _copy(tmp_path), Clock()
    s = ArtifactStore(root, check_interval_s=60, clock=clock)
    first, h0 = s.get(), s.hash
    squads = root / "Datasets/ipl_2027_squads.json"
    squads.write_text(squads.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    bump(squads, 1_000_000_000_000_000_000)
    clock.advance(61)
    assert s.get() is not first
    assert s.hash != h0


def test_every_bundle_data_file_changes_the_hash(tmp_path):
    from ipl_core.artifacts import BUNDLE_DATA_FILES, bundle_file_hash

    root = _copy(tmp_path)
    for i, rel in enumerate(BUNDLE_DATA_FILES):
        if not (root / rel).exists():
            continue
        before = bundle_file_hash(root)
        bump(root / rel, 1_000_000_000_000_000_000 + i * 1000)
        assert bundle_file_hash(root) != before, rel
