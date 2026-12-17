"""Fetch OpenStreetMap features around each venue from Overpass (with retries across mirrors).

Usage:
    python tools/venues/fetch_osm.py --centers tools/venues/centers.json --out <raw-dir>
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

USER_AGENT = "ipl-predictor-venue-build/0.1"


def query(la: float, lo: float) -> str:
    return (
        f"[out:json][timeout:120];("
        f"way(around:650,{la},{lo})[building];"
        f"relation(around:650,{la},{lo})[building];"
        f'way(around:650,{la},{lo})["building:part"];'
        f'way(around:1000,{la},{lo})[leisure~"stadium|pitch|track"];'
        f"relation(around:1000,{la},{lo})[leisure=stadium];"
        f'way(around:1200,{la},{lo})[natural~"water|coastline"];'
        f"relation(around:1500,{la},{lo})[natural=water];"
        f"way(around:1000,{la},{lo})[railway=rail];"
        f'way(around:900,{la},{lo})[highway~"trunk|primary|secondary"];'
        f");out geom;"
    )


def _write_atomic(dest: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.stem}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def fetch(key: str, la: float, lo: float, out_dir: Path, attempts: int = 8) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{key}.json"
    accepted_body: bytes | None = None
    accepted_srv: str | None = None

    for i in range(attempts):
        srv = SERVERS[i % len(SERVERS)]
        host = urllib.parse.urlsplit(srv).netloc or srv
        try:
            req = urllib.request.Request(
                srv,
                data=urllib.parse.urlencode({"data": query(la, lo)}).encode(),
                headers={"User-Agent": USER_AGENT},
            )
            body = urllib.request.urlopen(req, timeout=180).read()
            payload = json.loads(body.decode("utf-8"))
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:
            print(f"{key}: {host} failed ({type(exc).__name__})", file=sys.stderr)
        else:
            if isinstance(payload, dict) and isinstance(payload.get("elements"), list):
                accepted_body = body
                accepted_srv = srv
                break
            print(f"{key}: {host} failed (invalid Overpass payload)", file=sys.stderr)
        time.sleep(10 * (i + 1))  # public servers are often at capacity: back off

    if accepted_body is None or accepted_srv is None:
        raise RuntimeError(f"{key}: all Overpass servers failed")

    _write_atomic(dest, accepted_body)
    return accepted_srv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch raw Overpass OpenStreetMap dumps for each venue in a centers JSON file."
    )
    parser.add_argument(
        "--centers",
        type=Path,
        required=True,
        help="Path to centers.json mapping venue key to [lat, lon]",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for raw <key>.json Overpass dumps",
    )
    args = parser.parse_args(argv)

    with args.centers.open("r", encoding="utf-8") as fh:
        centers: dict[str, list[float]] = json.load(fh)

    for key, (la, lo) in centers.items():
        print(key, fetch(key, la, lo, args.out), flush=True)
        time.sleep(3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
