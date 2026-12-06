#!/usr/bin/env python3
"""
Training labels for the learned feasibility model: real mine / quarry sites from OpenStreetMap
(osm_mines.json, fetched by seri_v2_fetch.py --only mines). One row per site, with its centre point,
what kind of site it is, what it extracts (when tagged), and whether it lies inside Karnataka.

    python integration/mine_labels.py --osm-dir seri_v2_data
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as Poly

sys.path.insert(0, str(Path(__file__).parent))
from seri_compute import load_elements, rings_of   # noqa: E402

METALLIC = {"iron_ore", "gold", "manganese", "copper", "uranium", "bauxite", "chromite"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm-dir", default="seri_v2_data")
    a = ap.parse_args()
    osm = Path(a.osm_dir)
    rings = sorted((r for e in load_elements(osm / "osm_state.json") for r in rings_of(e)), key=len, reverse=True)
    state = Poly(np.array(rings[0]))
    rows = []
    for e in json.loads((osm / "osm_mines.json").read_text(encoding="utf-8"))["elements"]:
        t, c = e.get("tags", {}), e.get("center", e)
        if "lat" not in c:
            continue
        kind = t.get("landuse") or t.get("industrial") or t.get("man_made") or ("mine" if t.get("historic") else "?")
        res = (t.get("resource") or t.get("product") or t.get("mineral") or "").lower()
        rows.append(dict(osm_id=f"{e['type']}/{e['id']}", lon=c["lon"], lat=c["lat"], kind=kind, resource=res,
                         name=t.get("name", ""), historic=t.get("historic") == "mine",
                         metallic=bool(METALLIC & set(res.replace(",", ";").split(";")))))
    df = pd.DataFrame(rows)
    df["in_karnataka"] = state.contains_points(df[["lon", "lat"]].values)
    out = osm / "mine_sites.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} sites -> {out}  (inside Karnataka {df.in_karnataka.sum()}, metallic-tagged {df.metallic.sum()})")


if __name__ == "__main__":
    main()
