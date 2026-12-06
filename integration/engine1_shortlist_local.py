#!/usr/bin/env python3
"""
Local Engine 1 run -> candidates_<mineral>.csv + scores_<mineral>.csv for the SERI gate.

Mirrors the teammate's final_shortlist.py (same U-Net, seeds, steps, dilation, zone rule, KNOWN/BROWNFIELD/GREENFIELD
classes, output columns), imports her modules unchanged from engine1_local/. One switch:
  --litho-dir <folder>  -> U-Net + lithology and WoE + lithology, exactly her final model (needs geopandas, rasterio)
  (no --litho-dir)      -> geochemistry-only U-Net and WoE (her "U-Net" baseline). Interim, until the lithology file
                           is available; rock-group columns are left empty.

    python engine1_shortlist_local.py --data-dir u-net-with-woe-dataset --out-dir engine1_out [--litho-dir <folder>]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--code-dir", default=str(Path(__file__).resolve().parent.parent / "engine1_local"))
ap.add_argument("--litho-dir", default=None)
a = ap.parse_args()
sys.path.insert(0, a.code_dir)
import geominer_woe_rf as g, geominer_unet_planc as u, demo_woe as d, geominer_zones as Z, geominer_lineaments as LN

KX, KY, CELL = 111.32 * np.cos(np.radians(15)), 110.57, 2.0
STEPS, SEEDS, DILATE = 150, 3, 3                     # same as final_shortlist.py
ANOM = {"gold": ["AU", "AS_"], "iron": ["FE2O3"], "manganese": ["MNO"]}
OUT = Path(a.out_dir); OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()

if a.litho_dir:
    import geominer_litho as L, geominer_litho_compare as lc
    tables, chosen, G = lc.prepare(a.data_dir, a.litho_dir, cache=OUT / "litho_grid.npz")
    MODEL = "U-Net + litho"
else:
    stream = g.load_stream(g.find(a.data_dir, "*Stream_Sediments*.kmz"))
    tables = {n: g.prepare(n, j, stream, g.load_minerals(g.find(a.data_dir, "*Minerals_Kar*.kml"))) for n, j in g.JOBS.items()}
    G = None
    MODEL = "U-Net (geochemistry only, no lithology)"
print(f"model: {MODEL}  | data ready ({time.time()-t0:.0f}s)", flush=True)

mn = g.load_minerals(g.find(a.data_dir, "*Minerals_Kar*.kml"))
lines, _ = LN.load_lineaments(g.find(a.data_dir, "*ineament*.kmz"))
mxy = np.c_[mn.lon.values * KX, mn.lat.values * KY]
all_tree = cKDTree(mxy)
rk = lambda s: pd.Series(s).rank(pct=True).values

for name, c in tables.items():
    t1 = time.time()
    allc = np.zeros(len(c), bool)
    # Stage 1: final model on ALL labelled cells (as in final_shortlist.py)
    if G is not None:
        R = lc.build_raster(c, u.KEYS[name], allc, G)
    else:
        R = u.Raster(c, u.KEYS[name], ~allc)
    pr = np.zeros(len(c))
    for s in range(SEEDS):
        pr += 1 / (1 + np.exp(-u.predict(u.train_model(R, ~allc, STEPS, 12, 9000 + s, DILATE, 100.0), R)))
        print(f"  {name}: seed {s+1}/{SEEDS} trained ({time.time()-t1:.0f}s)", flush=True)
    c["unet_litho"] = pr / SEEDS                      # column name kept so downstream scripts work unchanged
    allidx = np.arange(len(c))
    if G is not None:
        layers = lc.woe_setup(c, d.REF[name], L.WOE_LITHO[name], c)
        c["woe_litho"] = lc.woe_scores(c, layers, allidx)
    else:
        g.classify(c, d.REF[name])
        c["woe_litho"] = sum(g.woe_table(c, e, allidx)["W+"].values[c[e + "_k"].values] for e in d.REF[name])
    c["unet_pct"], c["woe_pct"] = rk(c.unet_litho), rk(c.woe_litho)
    LN.add_distance(c, lines)
    for e in ANOM[name]:
        c[e + "_pct"] = rk(c[e].values)
    # Stage 2: zones -> peaks -> 5 km candidates
    cx, cy = c.cx.values, c.cy.values
    pk, zone, nz, flag = Z.zones_and_peaks(cx, cy, c.unet_litho.values)
    mem = Z.candidate_members(cx, cy, pk)
    zsize = pd.Series(zone[zone > 0]).value_counts()
    tgt_tree = cKDTree(mxy[mn.mineral.isin(g.JOBS[name]["names"]).values])
    full = 21
    rows = []
    for rnk, (p, m) in enumerate(zip(pk, mem), 1):
        px, py = (cx[p] + 0.5) * CELL, (cy[p] + 0.5) * CELL
        dt, _ = tgt_tree.query([px, py]); da, ia = all_tree.query([px, py])
        cls = "KNOWN" if dt <= 5 else ("BROWNFIELD" if dt <= 15 else "GREENFIELD")
        r = dict(rank=rnk, category=cls, lat=round(py / KY, 4), lon=round(px / KX, 4),
                 unet_peak=round(float(c.unet_litho.values[p]), 3), unet_pct=round(float(c.unet_pct.values[p]) * 100, 2),
                 zone_id=int(zone[p]), zone_km2=int(4 * zsize.get(zone[p], 0)),
                 woe_litho_max_pct=round(float(c.woe_pct.values[m].max()) * 100, 1),
                 woe_agrees=bool(c.woe_pct.values[m].max() >= 0.95))
        for e in ANOM[name]:
            r[f"{e}_max_pct"] = round(float(c[e + "_pct"].values[m].max()) * 100, 1)
        if G is not None:
            fr = c.loc[c.index[m], ["L_" + k for k in L.GROUPS]].mean()
            pres = c.loc[c.index[m], ["P_" + k for k in L.GROUPS]].max()
            rocks = ", ".join(f"{k[2:]} {v*100:.0f}%" for k, v in fr.sort_values(ascending=False).items() if v >= 0.10)
            thin = ",".join(k[2:] for k, v in pres.items() if v and k[2:] in L.THIN)
        else:
            rocks, thin = "", ""
        r.update(rock_groups=rocks, thin_units_present=thin, lineament_km=round(float(c.LIN_KM.values[p]), 1),
                 nearest_same_mineral_km=round(float(dt), 1),
                 nearest_any_occurrence=f"{mn.mineral.values[ia]} {da:.1f} km",
                 data_coverage_pct=round(100 * min(1, len(m) / full), 0), edge_of_data=bool(len(m) < 0.7 * full),
                 model=MODEL)
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"candidates_{name}.csv", index=False)
    c[["cx", "cy", "pos", "unet_litho", "woe_litho", "unet_pct", "woe_pct", "LIN_KM"]].to_csv(OUT / f"scores_{name}.csv", index=False)
    print(f"===== {name}: cells {len(c)}, flagged {flag.sum()} -> {nz} zones, {len(pk)} candidates: "
          f"{T.category.value_counts().to_dict()} ({time.time()-t1:.0f}s)", flush=True)
print(f"done, total {time.time()-t0:.0f}s -> {OUT}")
