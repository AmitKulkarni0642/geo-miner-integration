#!/usr/bin/env python3
"""
Geo-Miner integrated backend API (Engine 1 + SERI). Serves the outputs of run_pipeline.py; no fabricated numbers.

    uvicorn integration.api:app --port 8000          (from the project folder)
    open http://127.0.0.1:8000/docs                  (interactive docs)

Endpoints
  GET  /health                       status + which pipeline run is loaded
  GET  /summary                      per-mineral counts of KNOWN DEPOSIT / MINABLE TARGET / PROSPECTIVE ZONE / NO SERI DATA
  GET  /zones?mineral=&decision=     candidate zones with U-Net score, SERI risk, main risk driver, rock groups, decision
  GET  /zones/{mineral}/{rank}       one zone in full
  GET  /point?lat=&lon=&mineral=     any location: nearest Engine 1 cell (score percentile), SERI risk around it,
                                     and the same decision rule applied to that point
  GET  /maps/{mineral}               integration map PNG
  POST /reload                       re-read outputs after a new pipeline run
Set GEOMINER_OUTPUT to point at another output folder (default: <project>/geominer_output).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("GEOMINER_OUTPUT", ROOT / "geominer_output"))
KX, KY, CELL = 111.32 * np.cos(np.radians(15)), 110.57, 2.0
MINERALS = ["gold", "iron", "manganese"]
RISKS = ["Nature_Risk", "Cult_Risk", "Econ_Risk", "Logistics_Risk"]
AHP = {"Nature_Risk": 0.35, "Cult_Risk": 0.35, "Econ_Risk": 0.15, "Logistics_Risk": 0.15}

app = FastAPI(title="Geo-Miner integrated backend", version="1.0",
              description="Engine 1 (U-Net + lithology prospectivity) gated by SERI feasibility.")
S = {}


def clean(df):
    return json.loads(df.replace({np.nan: None}).to_json(orient="records"))


def load():
    man = OUT / "manifest.json"
    if not man.exists():
        raise RuntimeError(f"no pipeline output in {OUT}; run integration/run_pipeline.py first")
    S["manifest"] = json.loads(man.read_text())
    seri = pd.read_csv(S["manifest"]["settings"]["seri_csv"]).dropna(subset=["Longitude", "Latitude", "SERI_Target"] + RISKS)
    S["seri"], S["seri_tree"] = seri, cKDTree(np.c_[seri.Longitude * KX, seri.Latitude * KY])
    S["thr"] = float(seri.SERI_Target.quantile(S["manifest"]["settings"]["minable_quantile"]))
    S["zones"], S["cells"] = {}, {}
    for m in MINERALS:
        z, c = OUT / "final" / f"integrated_{m}.csv", OUT / "engine1" / f"scores_{m}.csv"
        if z.exists():
            S["zones"][m] = pd.read_csv(z)
        if c.exists():
            c = pd.read_csv(c)
            S["cells"][m] = (c, cKDTree(np.c_[(c.cx + 0.5) * CELL, (c.cy + 0.5) * CELL]))


@app.on_event("startup")
def _startup():
    load()


def need(m):
    if m not in S["zones"]:
        raise HTTPException(404, f"unknown mineral '{m}', use one of {list(S['zones'])}")


@app.get("/health")
def health():
    return dict(status="ok", output_dir=str(OUT), created=S["manifest"]["created"],
                engine1_model=S["manifest"]["engine1_model"], minable_threshold=round(S["thr"], 4),
                radius_km=S["manifest"]["settings"]["radius_km"])


@app.get("/summary")
def summary():
    return dict(engine1_model=S["manifest"]["engine1_model"], minable_threshold=round(S["thr"], 4),
                minerals=S["manifest"]["summary"])


@app.get("/zones")
def zones(mineral: str = Query(..., description="gold | iron | manganese"),
          decision: str | None = Query(None, description="KNOWN DEPOSIT | MINABLE TARGET | PROSPECTIVE ZONE | NO SERI DATA"),
          limit: int = 200):
    need(mineral)
    z = S["zones"][mineral]
    if decision:
        z = z[z.decision.str.upper() == decision.upper()]
    return dict(mineral=mineral, count=len(z), zones=clean(z.head(limit)))


@app.get("/zones/{mineral}/{rank}")
def zone(mineral: str, rank: int):
    need(mineral)
    z = S["zones"][mineral]
    z = z[z["rank"] == rank]
    if z.empty:
        raise HTTPException(404, f"no zone with rank {rank} for {mineral}")
    return clean(z)[0]


@app.get("/point")
def point(lat: float, lon: float, mineral: str, radius_km: float | None = None):
    """Engine 1 score at the nearest 2 km cell + SERI risk within radius, combined with the same rule as the gate.
    Geological flag = cell in the top 5% of U-Net scores (the zone cut-off used by Engine 1)."""
    need(mineral)
    r = radius_km or S["manifest"]["settings"]["radius_km"]
    x, y = lon * KX, lat * KY
    out = dict(lat=lat, lon=lon, mineral=mineral, radius_km=r)
    if mineral in S["cells"]:
        c, tree = S["cells"][mineral]
        d, i = tree.query([x, y])
        out.update(nearest_cell_km=round(float(d), 2), has_geochem_data=bool(d <= 2.0),
                   unet_pct=round(float(c.unet_pct.values[i]) * 100, 2), woe_pct=round(float(c.woe_pct.values[i]) * 100, 2),
                   known_deposit_cell=bool(c.pos.values[i]), lineament_km=round(float(c.LIN_KM.values[i]), 1))
        out["geologically_prospective"] = bool(out["has_geochem_data"] and c.unet_pct.values[i] >= 0.95)
    idx = S["seri_tree"].query_ball_point([x, y], r + 1e-9)
    if idx:
        p = S["seri"].iloc[idx]
        comp = {k: float(p[k].median()) for k in RISKS}
        risk = float(p.SERI_Target.median())
        out.update(seri_points=len(idx), seri_risk=round(risk, 4), minable=bool(risk <= S["thr"]),
                   main_risk_driver=max(comp, key=lambda k: AHP[k] * comp[k]).replace("_Risk", ""),
                   **{k.lower(): round(v, 3) for k, v in comp.items()})
    else:
        out.update(seri_points=0, seri_risk=None, minable=None)
    if out.get("known_deposit_cell"):
        out["decision"] = "KNOWN DEPOSIT"
    elif not out.get("geologically_prospective"):
        out["decision"] = "NOT PROSPECTIVE (geology)"
    elif out["minable"] is None:
        out["decision"] = "NO SERI DATA"
    else:
        out["decision"] = "MINABLE TARGET" if out["minable"] else "PROSPECTIVE ZONE"
    return out


@app.get("/maps/{mineral}")
def map_png(mineral: str):
    f = OUT / "final" / f"integration_map_{mineral}.png"
    if not f.exists():
        raise HTTPException(404, "map not found")
    return FileResponse(f, media_type="image/png")


@app.post("/reload")
def reload():
    load()
    return health()
