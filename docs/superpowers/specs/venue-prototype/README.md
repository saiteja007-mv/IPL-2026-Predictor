# 3D venue prototype (throwaway, reference only)

The spike that settled the 3D-ground approach in
[the redesign design doc](../2026-12-16-nextjs-fastapi-redesign-design.md). It is not product code;
the build starts from it.

- `grounds-14-prototype.html`: open in a browser (needs internet for three.js from jsdelivr). All 14
  venues, the deck and the toss coin. Win numbers are made up.
- `venues/<key>.json`: per-venue geometry derived from OpenStreetMap: 180-sample outfield and outer-wall
  radius profiles, building footprints (`[height or 0, x, z, ...]` in metres from the field centre,
  x east, z south), water, rail, roads, nearby grounds, and `src` notes on what was estimated.
- `centers.json`: venue centre coordinates (Nominatim).
- `osm_auto.py <key> <lat> <lon>`: turns a raw Overpass dump `<key>.json` into `v_<key>.json`.
- `fetch_osm.py`: the Overpass query with mirror fallback and back-off. A tidied copy of the query
  that produced the data; not re-run in this form.
- `template.html` + `build_page.py`: the page template (per-venue style config `VENUES`, stadium
  builder) and the script that injects `v_*.json` into it. Paths in `build_page.py` point at the
  session scratch folder.

## Data licence

Venue geometry is derived from OpenStreetMap data, © OpenStreetMap contributors, available under the
Open Database License (ODbL) 1.0: https://www.openstreetmap.org/copyright. Any page that shows it
must credit "© OpenStreetMap contributors".
