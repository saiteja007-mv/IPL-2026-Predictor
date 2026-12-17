"""Prototype: fetch OpenStreetMap features around each venue from Overpass (with retries across mirrors).
Usage: python fetch_osm.py            (reads centers.json, writes <key>.json per venue)
"""
import json, time, urllib.parse, urllib.request

SERVERS = ['https://overpass-api.de/api/interpreter',
           'https://overpass.private.coffee/api/interpreter',
           'https://maps.mail.ru/osm/tools/overpass/api/interpreter']

def query(la, lo):
    return (f'[out:json][timeout:120];(way(around:650,{la},{lo})[building];relation(around:650,{la},{lo})[building];'
            f'way(around:650,{la},{lo})["building:part"];way(around:1000,{la},{lo})[leisure~"stadium|pitch|track"];'
            f'relation(around:1000,{la},{lo})[leisure=stadium];way(around:1200,{la},{lo})[natural~"water|coastline"];'
            f'relation(around:1500,{la},{lo})[natural=water];way(around:1000,{la},{lo})[railway=rail];'
            f'way(around:900,{la},{lo})[highway~"trunk|primary|secondary"];);out geom;')

def fetch(key, la, lo, attempts=8):
    for i in range(attempts):
        srv = SERVERS[i % len(SERVERS)]
        try:
            body = urllib.request.urlopen(urllib.request.Request(
                srv, data=urllib.parse.urlencode({'data': query(la, lo)}).encode(),
                headers={'User-Agent': 'ipl-predictor-venue-build/0.1'}), timeout=180).read()
            if body[:1] == b'{':
                open(f'{key}.json', 'wb').write(body)
                return srv
        except Exception:
            pass
        time.sleep(10 * (i + 1))   # public servers are often at capacity: back off
    raise RuntimeError(f'{key}: all Overpass servers failed')

if __name__ == '__main__':
    for key, (la, lo) in json.load(open('centers.json')).items():
        print(key, fetch(key, la, lo), flush=True)
        time.sleep(3)
