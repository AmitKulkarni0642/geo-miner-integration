#!/usr/bin/env python3
"""Final two-stage run on ALL labelled cells.
Stage 1: U-Net + litho (3 seeds) -> statewide score.  Stage 2: top 5 % cells -> zones -> peaks (10 km NMS) ->
5 km candidates, ranked by U-Net score. Each candidate is classed by distance from its peak to the nearest known
occurrence of the SAME mineral: <=5 km KNOWN, 5-15 km BROWNFIELD, >15 km GREENFIELD.
Evidence columns are information only (no weights): key-element anomaly, rock groups, lineament distance,
WoE + litho agreement, nearest occurrence of any mineral, data coverage."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geominer_woe_rf as g, geominer_unet_planc as u, demo_woe as d, geominer_litho as L
import geominer_litho_compare as lc, geominer_zones as Z, geominer_lineaments as LN

OUT = Path("/home/claude/real_out/final"); OUT.mkdir(parents=True, exist_ok=True)
STEPS, SEEDS, DILATE = 150, 3, 3
ANOM = {"gold": ["AU", "AS_"], "iron": ["FE2O3"], "manganese": ["MNO"]}
tables, chosen, G = lc.prepare("/home/claude/realdata", "/home/claude/data/litho_zip", cache="/home/claude/real_out/litho_grid.npz")
mn = g.load_minerals("/home/claude/realdata/Minerals_Kar.kml")
lines, _ = LN.load_lineaments("/home/claude/realdata/Lineament Tectonic.shp.kmz")
mxy = np.c_[mn.lon.values * L.KX, mn.lat.values * L.KY]
all_tree = cKDTree(mxy)
rk = lambda s: pd.Series(s).rank(pct=True).values

for name, c in tables.items():
    allc = np.zeros(len(c), bool)
    # Stage 1: final models on ALL labelled cells
    R = lc.build_raster(c, u.KEYS[name], allc, G)
    pr = np.zeros(len(c))
    for s in range(SEEDS):
        pr += 1 / (1 + np.exp(-u.predict(u.train_model(R, ~allc, STEPS, 12, 9000 + s, DILATE, 100.0), R)))
    c["unet_litho"] = pr / SEEDS
    allidx = np.arange(len(c))
    layers = lc.woe_setup(c, d.REF[name], L.WOE_LITHO[name], c)
    c["woe_litho"] = lc.woe_scores(c, layers, allidx)
    c["unet_pct"], c["woe_pct"] = rk(c.unet_litho), rk(c.woe_litho)
    LN.add_distance(c, lines)
    for e in ANOM[name]:
        c[e + "_pct"] = rk(c[e].values)
    # Stage 2
    cx, cy = c.cx.values, c.cy.values
    pk, zone, nz, flag = Z.zones_and_peaks(cx, cy, c.unet_litho.values)
    mem = Z.candidate_members(cx, cy, pk)
    zsize = pd.Series(zone[zone > 0]).value_counts()
    tgt = mn.mineral.isin(g.JOBS[name]["names"]).values
    tgt_tree = cKDTree(mxy[tgt])
    full = 21                                      # cells in a 5 km disk with full data coverage
    rows = []
    for rnk, (p, m) in enumerate(zip(pk, mem), 1):
        px, py = (cx[p] + 0.5) * L.CELL, (cy[p] + 0.5) * L.CELL
        dt, it = tgt_tree.query([px, py]); da, ia = all_tree.query([px, py])
        cls = "KNOWN" if dt <= 5 else ("BROWNFIELD" if dt <= 15 else "GREENFIELD")
        fr = c.loc[c.index[m], ["L_" + k for k in L.GROUPS]].mean()
        pres = c.loc[c.index[m], ["P_" + k for k in L.GROUPS]].max()
        top = fr.sort_values(ascending=False)
        rocks = ", ".join(f"{k[2:]} {v*100:.0f}%" for k, v in top.items() if v >= 0.10)
        thin = ",".join(k[2:] for k, v in pres.items() if v and k[2:] in L.THIN)
        r = dict(rank=rnk, category=cls, lat=round(py / L.KY, 4), lon=round(px / L.KX, 4),
                 unet_peak=round(float(c.unet_litho.values[p]), 3), unet_pct=round(float(c.unet_pct.values[p]) * 100, 2),
                 zone_id=int(zone[p]), zone_km2=int(4 * zsize.get(zone[p], 0)),
                 woe_litho_max_pct=round(float(c.woe_pct.values[m].max()) * 100, 1),
                 woe_agrees=bool(c.woe_pct.values[m].max() >= 0.95))
        for e in ANOM[name]:
            r[f"{e}_max_pct"] = round(float(c[e + "_pct"].values[m].max()) * 100, 1)
        r.update(rock_groups=rocks, thin_units_present=thin, lineament_km=round(float(c.LIN_KM.values[p]), 1),
                 nearest_same_mineral_km=round(float(dt), 1),
                 nearest_any_occurrence=f"{mn.mineral.values[ia]} {da:.1f} km",
                 data_coverage_pct=round(100 * min(1, len(m) / full), 0), edge_of_data=bool(len(m) < 0.7 * full))
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"candidates_{name}.csv", index=False)
    c[["cx", "cy", "lon", "lat", "pos", "unet_litho", "woe_litho", "unet_pct", "woe_pct", "LIN_KM"]].to_csv(OUT / f"scores_{name}.csv", index=False) \
        if "lon" in c else c[["cx", "cy", "pos", "unet_litho", "woe_litho", "unet_pct", "woe_pct", "LIN_KM"]].to_csv(OUT / f"scores_{name}.csv", index=False)
    print(f"\n===== {name}: cells {len(c)}, flagged {flag.sum()} -> {nz} zones, {len(pk)} candidates: "
          f"{T.category.value_counts().to_dict()}", flush=True)
print("done")
