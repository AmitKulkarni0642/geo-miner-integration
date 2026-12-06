#!/usr/bin/env python3
"""
Export everything the website needs from the integration backend (integration/app.py), the U-Net outputs and the
SERI-L model, so the Vercel site can run the integration decision in the browser without Python.

    python web_build/export_integration.py         (from final_integration/)

Writes webapp/data/{integration,unet}/ and webapp/data/check_points.json (expected answers from the Python backend,
used by web_build/check_decide.mjs to prove the browser rule gives the same decisions).
"""
import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "integration"))
sys.path.insert(0, str(ROOT))
import integration.app as A                                   # noqa: E402  (loads all data on import)
from integration.seri_compute import RES, KX, KY              # noqa: E402

W = ROOT / "webapp" / "data"
I, U = W / "integration", W / "unet"
S = A.S
MIN = list(A.MINERALS)
FACT = ["Forest cover", "Protected area overlap", "Distance to protected area", "Distance to road",
        "Distance to railway", "Distance to town", "Settlement density", "SERI economics", "None (all factors favourable)"]


def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def main():
    I.mkdir(parents=True, exist_ok=True); U.mkdir(parents=True, exist_ok=True)
    rule = dict(geo_pct=A.GEO_PCT, feas_pct=A.FEAS_PCT, veto_km=A.VETO_KM, esz_km=A.ESZ_KM, city_km=A.CITY_KM,
                town_km=A.TOWN_KM, known_km=A.KNOWN_KM, e1_cell=A.E1_CELL, l_cell=A.L_CELL, kx=KX, ky=KY)
    dump(I / "rule.json", rule)
    dump(I / "summary.json", A.summary())
    dump(I / "zones.json", A.zones("any", None, 1000))
    tr = A.trust()                                             # public copy: no SERI comparison rows or audit notes
    tr.pop("seri_data_check", None)
    tr["comparison"] = [r for r in tr["comparison"] if not r["model"].startswith("SERI")]
    tr["limits"] = [l for l in tr["limits"] if "SERI" not in l]
    dump(I / "trust.json", tr)
    dump(I / "health.json", A.health())
    dump(I / "outline.json", S.outline)

    # map layers (same PNG code as the dashboard)
    for kind in ("potential", "verdict"):
        for m in MIN + ["any"]:
            (I / f"layer_{kind}_{m}.png").write_bytes(A.layer_png(kind, m))
    (I / "layer_feasibility.png").write_bytes(A.layer_png("feasibility", "any"))
    dump(I / "layer_bounds.json", A.bounds())

    # Engine 1 percentiles on the 2 km grid: uint16 = round(pct*10), 65535 = no data
    e1 = {}
    for m in MIN:
        s = S.scores[m]
        x0, y0 = int(s.cx.min()), int(s.cy.min())
        nx, ny = int(s.cx.max()) - x0 + 1, int(s.cy.max()) - y0 + 1
        g = np.full((ny, nx), 65535, np.uint16)
        g[s.cy.values - y0, s.cx.values - x0] = np.round(s.pct.values * 10).astype(np.uint16)
        e1[m] = dict(x0=x0, y0=y0, nx=nx, ny=ny, data=b64(g))
    dump(I / "engine1_grid.json", e1)

    # SERI-L cells (5 km): values the decision and the explanation need
    c = S.cells
    lim = [FACT.index(v) for v in c.limiting_factor]
    cols = ["x", "y", "lon", "lat", "feasibility_pct", "forest_cover_pct", "protected_overlap_pct", "protected_dist_km",
            "road_km", "rail_km", "nearest_town_km", "settlement_pressure", "econ_v1", "label"]
    rows = np.c_[c[cols].astype(float).round(4).values, lim].tolist()
    dump(I / "cells.json", dict(cols=cols + ["limiting"], factors=FACT, rows=rows))

    # protected-area distance raster used by the hard stop: 0 = >10 km, 1 = 1-10 km, 2 = <=1 km (0.25 km pixels)
    pd_ = np.round(S.seri.prot_dist, 1)                        # the backend compares the distance rounded to 0.1 km
    cls = np.zeros(pd_.shape, np.uint8)
    cls[pd_ <= A.ESZ_KM] = 1
    cls[pd_ <= A.VETO_KM] = 2
    flat = cls.ravel()
    cut = np.flatnonzero(np.diff(flat)) + 1                    # run-length encoding, row-major
    starts = np.r_[0, cut]
    lens = np.diff(np.r_[starts, flat.size]).astype(np.uint32)
    G = S.seri.G
    dump(I / "protected.json", dict(x0=G.x0, y0=G.y0, nx=G.nx, ny=G.ny, res=RES,
                                    values=b64(flat[starts].astype(np.uint8)), lengths=b64(lens),
                                    note="0 = more than 10 km, 1 = 1-10 km, 2 = within 1 km of a protected area; "
                                         "row = floor((lat*ky - y0)/res), col = floor((lon*kx - x0)/res)"))
    w = S.seri.pl_w
    dump(I / "urban_points.json", dict(city=S.seri.pl_xy[w == 10].round(3).tolist(), town=S.seri.pl_xy[w == 4].round(3).tolist()))
    known = {}
    for m in MIN:
        known[m] = S.known[m].data.round(3).tolist()
    dump(I / "known_points.json", known)

    # SERI-L results for the integration page
    dump(I / "seri_l_meta.json", json.loads((ROOT / "seri_learned_out" / "meta.json").read_text()))

    # U-Net outputs
    summ = pd.read_csv(ROOT / "unet_results" / "litho_compare_summary.csv")
    dump(U / "test_summary.json", summ.round(4).to_dict("records"))
    dump(U / "confusion.json", pd.read_csv(ROOT / "unet_results" / "confusion_matrix_unet_litho.csv").round(4).to_dict("records"))
    eff = pd.read_csv(ROOT / "unet_results" / "litho_effect_auc.csv")
    dump(U / "litho_effect.json", eff.round(4).to_dict("records"))
    for f in (ROOT / "unet_results").glob("*.png"):
        im = Image.open(f).convert("RGB")
        if im.width > 1800:
            im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        im.save(U / f.name, optimize=True)
    cand = {}
    for m in MIN:
        k = pd.read_csv(A.ENGINE1 / f"candidates_{m}.csv")
        keep = [x for x in ["rank", "category", "lat", "lon", "unet_pct", "zone_id", "zone_km2", "woe_litho_max_pct", "woe_agrees",
                            "rock_groups", "lineament_km", "nearest_same_mineral_km", "nearest_any_occurrence"] if x in k]
        cand[m] = k[keep].astype(object).where(k[keep].notna(), None).to_dict("records")
    dump(U / "candidates.json", cand)
    cnt = {m: dict(cells=int(len(S.scores[m])), sites=int(S.scores[m].pos.sum()),
                   top5=int((S.scores[m].pct >= 95).sum())) for m in MIN}
    dump(U / "grid_counts.json", cnt)

    # expected answers from the Python backend for the browser-rule check
    rng = np.random.default_rng(1)
    pts = [(float(la), float(lo)) for la, lo in zip(rng.uniform(11.6, 18.4, 1500), rng.uniform(74.1, 78.6, 1500))]
    for m in MIN:                                              # plus every zone peak and points near them
        for r in S.cands[m].itertuples():
            pts.append((r.lat, r.lon)); pts.append((r.lat + rng.normal(0, .02), r.lon + rng.normal(0, .02)))
    exp = []
    for la, lo in pts:
        for m in ["any"] + MIN:
            if m != "any" and rng.random() > 0.34:
                continue
            p = A.point(la, lo, m)
            f = p["feasibility"]
            exp.append(dict(lat=la, lon=lo, mineral=m, decision=p["decision"], best=p["engine1"]["best_mineral"],
                            geo=p["engine1"]["percentiles"], feas=f["feasibility_pct"], hard=f["hard_stop_type"],
                            esz=f["eco_sensitive_zone"], limiting=f["limiting_factor"]))
    dump(ROOT / "web_build" / "check_points.json", exp)
    print("exported ->", W, "| check points:", len(exp))


if __name__ == "__main__":
    main()
