from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tools.venues import fetch_osm


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def test_truncated_reply_retries_next_mirror_and_writes_valid_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = iter([b'{"elements": [', b'{"elements": []}'])
    seen_urls: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: int = 180) -> _FakeResponse:
        seen_urls.append(req.full_url)
        return _FakeResponse(next(replies))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fetch_osm.time, "sleep", lambda _secs: None)

    srv = fetch_osm.fetch("wankhede", 18.9388, 72.8258, tmp_path, attempts=3)

    assert srv == fetch_osm.SERVERS[1]
    assert seen_urls == fetch_osm.SERVERS[:2]
    assert (tmp_path / "wankhede.json").read_bytes() == b'{"elements": []}'


def test_json_envelope_without_elements_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_urlopen(req: urllib.request.Request, timeout: int = 180) -> _FakeResponse:
        return _FakeResponse(b'{"remark": "runtime error: Query timed out"}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fetch_osm.time, "sleep", lambda _secs: None)

    with pytest.raises(RuntimeError, match="all Overpass servers failed"):
        fetch_osm.fetch("eden", 22.5646, 88.3433, tmp_path, attempts=2)

    assert not (tmp_path / "eden.json").exists()


def test_all_attempts_fail_leaves_no_output_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_urlopen(req: urllib.request.Request, timeout: int = 180) -> _FakeResponse:
        raise urllib.error.URLError("mirror unavailable")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fetch_osm.time, "sleep", lambda _secs: None)

    with pytest.raises(RuntimeError, match="all Overpass servers failed"):
        fetch_osm.fetch("chepauk", 13.0629, 80.2793, tmp_path, attempts=3)

    assert not (tmp_path / "chepauk.json").exists()
    assert list(tmp_path.iterdir()) == []
