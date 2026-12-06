#!/usr/bin/env python3
"""
SERI v2 data fetch: raw OpenStreetMap layers for Karnataka (ISO3166-2 IN-KA) via the Overpass API.
One request per layer, retried with back-off; raw JSON saved unmodified for provenance (ODbL, (c) OpenStreetMap
contributors). Run once; seri_compute.py reads these files.

    python integration/seri_v2_fetch.py --out seri_v2_data
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

URL = "https://overpass-api.de/api/interpreter"
AREA = 'area["ISO3166-2"="IN-KA"]->.ka;'
LAYERS = {   # name -> (overpass selection, output mode)
    "roads": ('way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"](area.ka);', "geom"),
    "rail": ('way["railway"="rail"](area.ka);', "geom"),
    "places": ('node["place"~"^(city|town|village|hamlet)$"](area.ka);', "body"),
    "protected": ('(nwr["boundary"="protected_area"](area.ka);nwr["leisure"="nature_reserve"](area.ka);'
                  'nwr["boundary"="national_park"](area.ka););', "geom"),
    "forest": ('(way["landuse"="forest"](area.ka);relation["landuse"="forest"](area.ka);'
               'way["natural"="wood"](area.ka);relation["natural"="wood"](area.ka););', "geom"),
    "state": ('relation["ISO3166-2"="IN-KA"];', "geom"),
    # Training labels for the learned feasibility model: places where mining actually happened.
    # Fetched over the whole study box (not just the state) so border cells are not falsely empty.
    "mines": ('(nwr["landuse"="quarry"]({bbox});nwr["industrial"="mine"]({bbox});nwr["landuse"="mining"]({bbox});'
              'nwr["man_made"~"^(mineshaft|adit)$"]({bbox});nwr["historic"="mine"]({bbox}););', "center tags"),
}
BBOX = "11.5,74.0,18.5,78.7"   # south, west, north, east (same box as Engine 1 / seri_compute)


def fetch(query, tries=(30, 60, 120, 240, 300, 300, 300, 300)):
    data = urllib.parse.urlencode({"data": query}).encode()
    for w in tries:
        try:
            req = urllib.request.Request(URL, data=data, headers={"User-Agent": "geo-miner-research/1.0"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except Exception as e:
            print(f"   retry in {w}s ({e})", flush=True)
            time.sleep(w)
    raise SystemExit("Overpass unavailable, try again later")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="seri_v2_data")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, (sel, mode) in LAYERS.items():
        if a.only and name not in a.only:
            continue
        f = out / f"osm_{name}.json"
        prefix = "" if name == "state" or "{bbox}" in sel else AREA
        q = f"[out:json][timeout:500];{prefix}{sel.replace('{bbox}', BBOX)}out {mode};"
        t0 = time.time()
        raw = fetch(q)
        f.write_bytes(raw)
        n = len(json.loads(raw)["elements"])
        meta[name] = dict(elements=n, mb=round(len(raw) / 1e6, 1), query=q, fetched=datetime.now().isoformat(timespec="seconds"))
        print(f"{name:10s} {n:7d} elements  {len(raw)/1e6:6.1f} MB  ({time.time()-t0:.0f}s)", flush=True)
        time.sleep(5)
    mf = out / "fetch_meta.json"
    old = json.loads(mf.read_text()) if mf.exists() else {}
    old.update(meta)
    mf.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
