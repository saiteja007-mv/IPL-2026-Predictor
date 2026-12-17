"""Fetch OpenStreetMap features around each venue from Overpass (with retries across mirrors).

Usage:
    python tools/venues/fetch_osm.py --centers tools/venues/centers.json --out <raw-dir>
"""
from __future__ import annotations

import argparse
import json
import time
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


def fetch(key: str, la: float, lo: float, out_dir: Path, attempts: int = 8) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{key}.json"
    for i in range(attempts):
        srv = SERVERS[i % len(SERVERS)]
        try:
            req = urllib.request.Request(
                srv,
                data=urllib.parse.urlencode({"data": query(la, lo)}).encode(),
                headers={"User-Agent": USER_AGENT},
            )
            body = urllib.request.urlopen(req, timeout=180).read()
            if body[:1] == b"{":
                dest.write_bytes(body)
                return srv
        except Exception:
            pass
        time.sleep(10 * (i + 1))  # public servers are often at capacity: back off
    raise RuntimeError(f"{key}: all Overpass servers failed")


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
