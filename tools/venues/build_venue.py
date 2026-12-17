"""Auto-pick the field and stadium outline from Overpass JSON, then write compact venue data.

Usage:
    python tools/venues/build_venue.py <raw.json> <key> <lat> <lon> <out.json>
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _rings(e: dict[str, Any]) -> dict[str, list[list[dict[str, float]]]]:
    if e["type"] == "way":
        return {"outer": [e.get("geometry", [])], "inner": []}
    r: dict[str, list[list[dict[str, float]]]] = {"outer": [], "inner": []}
    for m in e.get("members", []):
        if m.get("geometry"):
            r["inner" if m.get("role") == "inner" else "outer"].append(m["geometry"])
    return r


def _area_c(pts: list[tuple[float, float]]) -> tuple[float, tuple[float, float]]:
    """Shoelace area and centroid for points in metres."""
    a = cx = cz = 0.0
    for (x1, z1), (x2, z2) in zip(pts, pts[1:] + pts[:1]):
        f = x1 * z2 - x2 * z1
        a += f
        cx += (x1 + x2) * f
        cz += (z1 + z2) * f
    if abs(a) < 1e-6:
        return 0.0, (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    return abs(a) / 2, (cx / (3 * a), cz / (3 * a))


def _ray_max(
    segs: list[tuple[tuple[float, float], tuple[float, float]]],
    a: float,
) -> float | None:
    dx, dz = math.cos(a), math.sin(a)
    best: float | None = None
    for (x1, z1), (x2, z2) in segs:
        ex, ez = x2 - x1, z2 - z1
        den = dx * ez - dz * ex
        if abs(den) < 1e-9:
            continue
        t = (x1 * ez - z1 * ex) / den
        u = (x1 * dz - z1 * dx) / den
        if t > 0 and 0 <= u <= 1 and (best is None or t > best):
            best = t
    return best


def build(raw: dict[str, Any], lat: float, lon: float) -> dict[str, Any]:
    """Build compact venue geometry from a parsed Overpass JSON dump."""
    els = raw["elements"]
    kx, kz = math.cos(math.radians(lat)) * 111320, 110540

    def to_xy(p: dict[str, float], la0: float, lo0: float) -> tuple[float, float]:
        return ((p["lon"] - lo0) * kx, -(p["lat"] - la0) * kz)

    def poly_m(geom: list[dict[str, float]]) -> list[tuple[float, float]]:
        return [to_xy(p, lat, lon) for p in geom]

    # field: largest cricket (or unlabelled grass) pitch whose centroid is within 160 m of the geocoded point
    cands = []
    for e in els:
        t = e.get("tags", {})
        if e["type"] == "way" and t.get("leisure") == "pitch" and t.get("sport", "cricket") in ("cricket", "multi"):
            pts = poly_m(e["geometry"])
            a, c = _area_c(pts)
            if math.hypot(*c) < 160 and 6000 < a < 40000:
                cands.append((a, e))
    field = max(cands, key=lambda x: x[0])[1] if cands else None

    # stadium outline: largest building=stadium (way or relation) near the point, else leisure=stadium
    def near_big(pred) -> dict[str, Any] | None:
        best = None
        for e in els:
            if not pred(e.get("tags", {})):
                continue
            r = _rings(e)
            if not r["outer"]:
                continue
            pts = poly_m([p for g in r["outer"] for p in g])
            a, c = _area_c(pts)
            if math.hypot(*c) < 220 and a > 15000 and (best is None or a > best[0]):
                best = (a, e)
        return best[1] if best else None

    stad = near_big(lambda t: t.get("building") == "stadium") or near_big(
        lambda t: t.get("leisure") == "stadium"
    )

    # local origin = centre of the field (or of the stadium if no field)
    src_geom = field["geometry"] if field else [p for g in _rings(stad)["outer"] for p in g]
    la0 = sum(p["lat"] for p in src_geom) / len(src_geom)
    lo0 = sum(p["lon"] for p in src_geom) / len(src_geom)

    def xy(p: dict[str, float]) -> tuple[float, float]:
        return (round((p["lon"] - lo0) * kx, 1), round(-(p["lat"] - la0) * kz, 1))

    def edges(pts: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        return list(zip(pts, pts[1:]))

    n_samples = 180
    fsegs = edges([xy(p) for p in field["geometry"]]) if field else []
    osegs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if stad:
        for g in _rings(stad)["outer"]:
            osegs += edges([xy(p) for p in g])

    prof: dict[str, list[Any]] = {"field": [], "outer": []}
    for k in range(n_samples):
        a = k * 2 * math.pi / n_samples
        prof["field"].append(_ray_max(fsegs, a) if fsegs else None)
        prof["outer"].append(_ray_max(osegs, a) if osegs else None)

    notes: list[str] = []
    for name in prof:
        v = prof[name]
        if all(x is None for x in v):
            v[:] = [None] * n_samples
            continue
        for i in range(n_samples):
            if v[i] is None:
                v[i] = next(v[(i + d) % n_samples] for d in range(1, n_samples) if v[(i + d) % n_samples] is not None)

    if prof["field"][0] is None:
        prof["field"] = [68.0] * n_samples
        notes.append("field estimated")
    if prof["outer"][0] is None:
        prof["outer"] = [f + 38 for f in prof["field"]]
        notes.append("outline estimated")

    # guard: the outline must sit clearly outside the field
    bad = sum(1 for f, o in zip(prof["field"], prof["outer"]) if o < f + 12)
    if max(prof["outer"]) > 2.2 * max(prof["field"]):  # outline is a whole sports complex, not the stands
        prof["outer"] = [f + 38 for f in prof["field"]]
        notes.append("outline too big, estimated")
    elif bad > n_samples * 0.15:
        prof["outer"] = [f + 38 for f in prof["field"]]
        notes.append(f"outline replaced ({bad} angles too tight)")
    else:
        prof["outer"] = [max(o, f + 12) for f, o in zip(prof["field"], prof["outer"])]
    prof = {k: [round(x, 1) for x in v] for k, v in prof.items()}

    r_out = max(prof["outer"])

    def far(pts: list[tuple[float, float]]) -> bool:
        return all(math.hypot(x, z) > 1.04 * r_out for x, z in pts)

    skip = {field["id"] if field else None, stad["id"] if stad else None}
    buildings, water, rails, roads, grounds = [], [], [], [], []
    for e in els:
        t = e.get("tags", {})
        if e["id"] in skip:
            continue
        if e["type"] == "way":
            pts = [xy(p) for p in e.get("geometry", [])]
        else:
            pts = [xy(p) for g in _rings(e)["outer"] for p in g]
        if len(pts) < 2:
            continue
        if "building" in t or "building:part" in t:
            if not far(pts) or len(pts) < 4:
                continue
            h = None
            try:
                h = float(str(t.get("height", "")).replace("m", "").strip())
            except ValueError:
                pass
            if h is None and "building:levels" in t:
                try:
                    h = float(t["building:levels"]) * 3.2
                except ValueError:
                    pass
            buildings.append([round(h, 1) if h else 0] + [c for p in pts[:-1] for c in p])
        elif t.get("natural") in ("water", "coastline"):
            water.append([t["natural"][0]] + [c for p in pts for c in p])
        elif t.get("railway") == "rail":
            rails.append([c for p in pts for c in p])
        elif t.get("highway"):
            roads.append([12 if t["highway"] in ("trunk", "primary") else 8] + [c for p in pts for c in p])
        elif t.get("leisure") in ("pitch", "stadium", "track") and far(pts) and len(pts) >= 4:
            sport = t.get("sport", "")
            grounds.append(
                ["g" if sport in ("cricket", "soccer", "field_hockey", "hockey", "multi", "") else "c"]
                + [c for p in pts[:-1] for c in p]
            )

    return {
        "prof": prof,
        "buildings": buildings,
        "water": water,
        "rails": rails,
        "roads": roads,
        "grounds": grounds,
        "src": {
            "field": field and field["id"],
            "outline": stad and f"{stad['type']} {stad['id']}",
            "notes": notes,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build compact 3D venue geometry JSON from a raw Overpass dump."
    )
    parser.add_argument("raw", type=Path, help="Path to raw Overpass JSON file")
    parser.add_argument("key", help="Venue key (used for status output)")
    parser.add_argument("lat", type=float, help="Venue latitude")
    parser.add_argument("lon", type=float, help="Venue longitude")
    parser.add_argument("out", type=Path, help="Output venue JSON path")
    args = parser.parse_args(argv)

    with args.raw.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    data = build(raw, args.lat, args.lon)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))

    prof = data["prof"]
    buildings = data["buildings"]
    src = data["src"]
    print(
        f"{args.key:11} field {min(prof['field']):.0f}-{max(prof['field']):.0f}m "
        f"outer {min(prof['outer']):.0f}-{max(prof['outer']):.0f}m "
        f"| bld {len(buildings)} (h {sum(1 for b in buildings if b[0])}) "
        f"water {len(data['water'])} rail {len(data['rails'])} "
        f"roads {len(data['roads'])} grounds {len(data['grounds'])} "
        f"| field={src['field']} outline={src['outline']} {src['notes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
