# Venue OSM Data Tools

CLI tools to fetch OpenStreetMap geometry around each of the 14 IPL grounds and compile compact per-venue JSON files for the 3D venue renderer (`web/public/venues/<key>.json`).

## Files

- `centers.json`: Venue centre coordinates (`[lat, lon]`, sourced via Nominatim).
- `fetch_osm.py`: Fetches raw Overpass dumps (`<key>.json`) with mirror fallback and back-off.
- `build_venue.py`: Extracts 180-sample outfield and outer-wall radius profiles plus surrounding buildings, water, rails, roads, and nearby grounds into compact venue JSON.

## How to re-run

1. Fetch raw Overpass dumps into a temporary directory (do **not** commit raw dumps):

```bash
python tools/venues/fetch_osm.py --centers tools/venues/centers.json --out /tmp/ipl-osm-raw
```

2. Build each venue's compact JSON file from its raw dump using the `[lat, lon]` pair in `tools/venues/centers.json`:

```bash
python tools/venues/build_venue.py /tmp/ipl-osm-raw/<key>.json <key> <lat> <lon> /tmp/ipl-osm-built/<key>.json
```

For example:

```bash
python tools/venues/build_venue.py /tmp/ipl-osm-raw/kotla.json kotla 28.6377017 77.2431069 /tmp/ipl-osm-built/kotla.json
```

3. Copy the built `<key>.json` files into `web/public/venues/` (or write directly to `web/public/venues/<key>.json` in step 2) and verify with:

```bash
pytest tests/test_venue_data.py -v
```

## Data licence

Venue geometry is derived from OpenStreetMap data, © OpenStreetMap contributors, available under the
Open Database License (ODbL) 1.0: https://www.openstreetmap.org/copyright. Any page that shows it
must credit "© OpenStreetMap contributors".
