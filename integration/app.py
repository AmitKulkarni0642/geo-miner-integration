#!/usr/bin/env python3
"""
Geo-Miner integrated dashboard backend (Engine 1 + SERI-L).

  Engine 1   U-Net + lithology mineral potential, 2 km cells, percentile per mineral (geominer_output/engine1)
  SERI-L     feasibility learned from 285 real mine sites, tested out-of-region (seri_learned_out)
  Law        a site in or within 1 km of a sanctuary / national park, or in a built-up area, is never minable (hard stop);
             within 10 km it is flagged (default eco-sensitive zone: wildlife clearance needed)
  Decision   KNOWN deposit nearby -> KNOWN DEPOSIT
             Engine 1 top 5% and SERI-L top third and no hard stop -> MINABLE TARGET
             Engine 1 top 5% otherwise -> PROSPECTIVE ZONE (with the reason)

    .venv\\Scripts\\uvicorn integration.app:app --port 8001     ->  http://127.0.0.1:8001/
"""
import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from seri_compute import KX, KY, SeriV2, load_elements, rings_of   # noqa: E402

ENGINE1 = Path(os.environ.get("GEOMINER_ENGINE1", ROOT / "geominer_output" / "engine1"))
LEARNED = Path(os.environ.get("GEOMINER_LEARNED", ROOT / "seri_learned_out"))
OSM = Path(os.environ.get("GEOMINER_OSM", ROOT / "seri_v2_data"))
DATA = Path(os.environ.get("GEOMINER_DATA", ROOT / "u-net-with-woe-dataset"))
SERI_CSV = Path(os.environ.get("GEOMINER_SERI_CSV", ROOT / "SERI" / "data" / "karnataka_master_data.csv"))

MINERALS = {"gold": "Au", "iron": "Fe", "manganese": "Mn"}
GEO_PCT = 95.0       # Engine 1: top 5% of cells (same cut Engine 1 uses to form zones)
FEAS_PCT = 66.7      # SERI-L: top third of Karnataka (same idea as SERI's "Prime" tier)
VETO_KM = 1.0        # hard stop: in or within 1 km of a protected area
ESZ_KM = 10.0        # flag: default eco-sensitive zone
CITY_KM, TOWN_KM = 10.0, 2.0   # hard stop: built-up area (approx.: within 10 km of a city centre, 2 km of a town centre)
KNOWN_KM = 5.0       # a known occurrence of the mineral within 5 km -> KNOWN DEPOSIT
E1_CELL, L_CELL = 2.0, 5.0

app = FastAPI(title="Geo-Miner integrated backend", version="3.0")


# ---------------------------------------------------------------- load
class State:
    def load(self):
        self.scores, self.trees, self.cands = {}, {}, {}
        for m in MINERALS:
            s = pd.read_csv(ENGINE1 / f"scores_{m}.csv")
            s["x"], s["y"] = (s.cx + 0.5) * E1_CELL, (s.cy + 0.5) * E1_CELL
            s["pct"] = s.unet_pct * 100
            self.scores[m] = s
            self.trees[m] = cKDTree(s[["x", "y"]].values)
        self.cells = pd.read_csv(LEARNED / "cells_explained.csv")
        self.ctree = cKDTree(self.cells[["x", "y"]].values)
        self.seri = SeriV2(OSM, SERI_CSV)
        # known occurrences: the same points and mineral names Engine 1 uses for KNOWN / BROWNFIELD / GREENFIELD
        sys.path.insert(0, str(ROOT / "engine1_local"))
        import geominer_woe_rf as g
        mn = g.load_minerals(g.find(str(DATA), "*Minerals_Kar*.kml"))
        mxy = np.c_[mn.lon.values * KX, mn.lat.values * KY]
        self.known = {m: cKDTree(mxy[mn.mineral.isin(g.JOBS[m]["names"]).values]) for m in MINERALS}
        w = self.seri.pl_w
        self.city_tree, self.town_tree = cKDTree(self.seri.pl_xy[w == 10]), cKDTree(self.seri.pl_xy[w == 4])
        self.cells["urban"] = self.urban(self.cells.lon.values, self.cells.lat.values)
        self.cells["blocked"] = (self.cells.protected_dist_km <= VETO_KM) | self.cells.urban
        self.comparison = pd.read_csv(LEARNED / "comparison.csv")
        self.meta = json.loads((LEARNED / "meta.json").read_text())
        for m in MINERALS:
            c = pd.read_csv(ENGINE1 / f"candidates_{m}.csv")
            self.cands[m] = self.decide_zones(c, m)
        rings = sorted((r for e in load_elements(OSM / "osm_state.json") for r in rings_of(e)), key=len, reverse=True)
        ring = np.array(rings[0])[::20]
        self.outline = {"type": "Feature", "properties": {"name": "Karnataka"},
                        "geometry": {"type": "Polygon", "coordinates": [ring.round(4).tolist()]}}
        self.model = (self.cands["gold"].model.iloc[0] if "model" in self.cands["gold"] else "U-Net")

    def urban(self, lon, lat):
        xy = np.c_[np.atleast_1d(lon) * KX, np.atleast_1d(lat) * KY]
        return (self.city_tree.query(xy)[0] <= CITY_KM) | (self.town_tree.query(xy)[0] <= TOWN_KM)

    # SERI-L at points: nearest learned cell (5 km grid) if inside Karnataka
    def feasibility(self, lon, lat):
        lon, lat = np.atleast_1d(lon), np.atleast_1d(lat)
        d, i = self.ctree.query(np.c_[lon * KX, lat * KY])
        f = self.seri.score(lon, lat)
        urb = self.urban(lon, lat)
        out = []
        for k in range(len(lon)):
            inside = d[k] <= L_CELL * 0.75
            c = self.cells.iloc[i[k]]
            pdist = float(f.protected_dist_km.iloc[k])
            prot = pdist <= VETO_KM
            built = bool(urb[k])
            veto = prot or built
            pct = float(c.feasibility_pct) if inside else None
            ok = inside and not veto and pct >= FEAS_PCT
            if prot:
                reason = f"Hard stop: {'inside' if pdist == 0 else 'within 1 km of'} a protected area (Wildlife Protection Act)"
            elif built:
                reason = "Hard stop: built-up area (city or town)"
            elif not inside:
                reason = "Outside Karnataka: no feasibility model here"
            elif ok:
                reason = "In the top third of Karnataka for feasibility"
            else:
                reason = f"Feasibility in the lower two-thirds; main limiting factor: {c.limiting_factor}"
            out.append(dict(
                feasibility_pct=None if pct is None else round(pct, 1), feasible=bool(ok), hard_stop=bool(veto),
                hard_stop_type="protected area" if prot else ("built-up area" if built else None),
                eco_sensitive_zone=bool(pdist <= ESZ_KM and not veto), limiting_factor=None if ok or veto else c.limiting_factor,
                reason=reason,
                factors=dict(forest_cover_pct=float(f.forest_cover_pct.iloc[k]),
                             protected_area_km=pdist, road_km=float(f.road_km.iloc[k]),
                             rail_km=float(f.rail_km.iloc[k]), town_km=float(f.nearest_town_km.iloc[k]),
                             settlements_within_5km=float(f.settlement_pressure.iloc[k]),
                             seri_economics=None if pd.isna(f.econ_v1.iloc[k]) else float(f.econ_v1.iloc[k]))))
        return out

    def decide_zones(self, c, mineral):
        c = c.copy()
        fz = self.feasibility(c.lon.values, c.lat.values)
        c["feasibility_pct"] = [f["feasibility_pct"] for f in fz]
        c["hard_stop"] = [f["hard_stop"] for f in fz]
        c["eco_sensitive_zone"] = [f["eco_sensitive_zone"] for f in fz]
        c["protected_area_km"] = [f["factors"]["protected_area_km"] for f in fz]
        c["forest_cover_pct"] = [f["factors"]["forest_cover_pct"] for f in fz]
        c["road_km"] = [f["factors"]["road_km"] for f in fz]
        c["town_km"] = [f["factors"]["town_km"] for f in fz]
        known = c.category == "KNOWN"
        c["decision"] = np.where(known, "KNOWN DEPOSIT",
                         np.where([f["feasible"] for f in fz], "MINABLE TARGET",
                         np.where([f["feasibility_pct"] is None and not f["hard_stop"] for f in fz], "NO FEASIBILITY DATA",
                                  "PROSPECTIVE ZONE")))
        c["reason"] = np.where(known, [f"Known {mineral} occurrence {d:.1f} km away: already discovered" for d in c.nearest_same_mineral_km],
                               [f["reason"] for f in fz])
        return c


S = State()
S.load()


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def records(df):
    return [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def mineral_arg(mineral):
    m = mineral.lower()
    alias = {v.lower(): k for k, v in MINERALS.items()}
    m = alias.get(m, m)
    if m != "any" and m not in MINERALS:
        raise HTTPException(404, f"unknown mineral '{mineral}' (gold, iron, manganese, any)")
    return m


# ---------------------------------------------------------------- API
@app.get("/health")
def health():
    best = S.comparison.set_index("model")
    return dict(status="ok", engine1_model=S.model, engine1_dir=str(ENGINE1),
                feasibility_model="SERI-L (GCN trained on real mine sites)",
                feasibility_test_auc=float(best.loc["GCN", "auc"]), cells=int(S.meta["cells"]),
                rule=dict(geology_pct=GEO_PCT, feasibility_pct=FEAS_PCT, hard_stop_km=VETO_KM, eco_zone_km=ESZ_KM))


@app.get("/summary")
def summary():
    out = []
    for m, c in S.cands.items():
        out.append(dict(mineral=m, zones=len(c), **c.decision.value_counts().to_dict()))
    return out


@app.get("/zones")
def zones(mineral: str = "any", decision: str | None = None, limit: int = 500):
    m = mineral_arg(mineral)
    frames = [S.cands[k].assign(mineral=k) for k in (MINERALS if m == "any" else [m])]
    df = pd.concat(frames)
    if decision:
        df = df[df.decision.str.upper() == decision.upper()]
    cols = ["mineral", "rank", "category", "decision", "reason", "lat", "lon", "unet_pct", "feasibility_pct",
            "protected_area_km", "eco_sensitive_zone", "hard_stop", "forest_cover_pct", "road_km", "town_km",
            "rock_groups", "nearest_any_occurrence"]
    return records(df[cols].head(limit))


@app.get("/point")
def point(lat: float, lon: float, mineral: str = "any"):
    m = mineral_arg(mineral)
    x, y = lon * KX, lat * KY
    geo = {}
    for k in MINERALS:
        d, i = S.trees[k].query([x, y])
        geo[k] = round(float(S.scores[k].pct.iloc[i]), 1) if d <= E1_CELL * 0.75 else None
    pick = [k for k in (MINERALS if m == "any" else [m]) if geo[k] is not None]
    best = max(pick, key=lambda k: geo[k]) if pick else None
    near = None
    if best:
        c = S.cands[best]
        dz = np.hypot((c.lon - lon) * KX, (c.lat - lat) * KY)
        j = int(dz.idxmin())
        near = dict(rank=int(c.loc[j, "rank"]), category=c.loc[j, "category"], km=round(float(dz[j]), 1),
                    decision=c.loc[j, "decision"])
    feas = S.feasibility(lon, lat)[0]
    prospective = best is not None and geo[best] >= GEO_PCT
    if best is None:
        decision, why = "NO GEOCHEMISTRY DATA", "No stream-sediment samples here, so Engine 1 cannot judge (unknown, not 'no minerals')"
    elif not prospective:
        decision, why = "NOT PROSPECTIVE", f"Best mineral ({best}) is at the {geo[best]:.1f} percentile; Engine 1 needs the top 5%"
    elif S.known[best].n and S.known[best].query([x, y])[0] <= KNOWN_KM:
        decision, why = "KNOWN DEPOSIT", f"A known {best} occurrence lies {S.known[best].query([x, y])[0]:.1f} km away: already discovered"
    elif feas["feasible"]:
        decision, why = "MINABLE TARGET", f"Top 5% {best} potential and top-third feasibility, no legal hard stop"
    elif feas["feasibility_pct"] is None and not feas["hard_stop"]:
        decision, why = "NO FEASIBILITY DATA", feas["reason"]
    else:
        decision, why = "PROSPECTIVE ZONE", f"Top 5% {best} potential, but not minable now. {feas['reason']}"
    return dict(lat=lat, lon=lon, engine1=dict(best_mineral=best, percentiles=geo, prospective=prospective,
                                               nearest_zone=near),
                feasibility=feas, decision=decision, reason=why)


@app.get("/trust")
def trust():
    comp = records(S.comparison)
    return dict(comparison=comp, importance=S.meta["importance"], cells=S.meta["cells"], positives=S.meta["positives"],
                test=f"{S.meta['block_km']:g} km regions dealt into {S.meta['folds']} folds; models never train on "
                     f"cells in or within {S.meta['buffer_km']:g} km of the test region",
                seri_data_check=[
                    "SERI's original nature risk rates Bandipur National Park (0.32) lower than the Sandur mining belt (0.42)",
                    "SERI's original people risk gives Bengaluru 0.01, the lowest in the state",
                    "SERI's original network was trained on labels that are a fixed formula of its own inputs "
                    "(reproduced 100% by a one-line weighted sum), so it could not learn anything new"],
                limits=[
                    "Most training mines are stone quarries; the model learns where mining happens in general",
                    "It learns where mining already happens, not what is legally allowed; the protected-area rule stays a hard stop",
                    "OpenStreetMap misses some quarries and some forest; forest cover is under-counted in places",
                    "SERI's economics column is used but its origin is undocumented",
                    "Built-up areas are approximated as 10 km around city centres and 2 km around town centres",
                    "The GCN is about as good as simpler models (logistic regression, random forest)"])


@app.get("/state.geojson")
def outline():
    return JSONResponse(S.outline)


# ---------------------------------------------------------------- map layers (PNG overlays)
BOUNDS = (74.0, 11.5, 78.7, 18.5)   # lon_min, lat_min, lon_max, lat_max


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def to_png(rgba, lat_res):
    """rgba rows north->south, uniform in latitude -> resample rows to Web Mercator so Leaflet overlays line up."""
    h = rgba.shape[0]
    n = int(h * 1.0)
    my = np.linspace(merc(BOUNDS[3]), merc(BOUNDS[1]), n)
    lat = np.degrees(2 * np.arctan(np.exp(my)) - np.pi / 2)
    src = np.clip(((BOUNDS[3] - lat) / lat_res).astype(int), 0, h - 1)
    buf = io.BytesIO()
    Image.fromarray(rgba[src]).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def ramp(stops, v):
    stops = np.array(stops, float)
    pos = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(v, pos, stops[:, k]) for k in range(3)], -1)


POT = [(43, 24, 16), (110, 56, 30), (190, 104, 52), (236, 160, 96), (252, 222, 180)]
FEA = [(18, 38, 44), (22, 84, 92), (34, 136, 132), (96, 190, 160), (200, 240, 210)]
RES_DEG = 0.02


def blank():
    w = int((BOUNDS[2] - BOUNDS[0]) / RES_DEG); h = int((BOUNDS[3] - BOUNDS[1]) / RES_DEG)
    gx, gy = np.meshgrid(BOUNDS[0] + (np.arange(w) + 0.5) * RES_DEG, BOUNDS[3] - (np.arange(h) + 0.5) * RES_DEG)
    return gx, gy, np.zeros((h, w, 4), np.uint8)


def potential_grid(m):
    gx, gy, img = blank()
    pts = np.c_[gx.ravel() * KX, gy.ravel() * KY]
    best = np.full(len(pts), np.nan)
    for k in (MINERALS if m == "any" else [m]):
        d, i = S.trees[k].query(pts)
        v = np.where(d <= E1_CELL * 0.75, S.scores[k].pct.values[i], np.nan)
        best = np.fmax(best, v)
    return gx, gy, img, best.reshape(gx.shape)


@lru_cache(maxsize=16)
def layer_png(kind, m):
    if kind == "potential":
        gx, gy, img, v = potential_grid(m)
        ok = ~np.isnan(v)
        img[ok, :3] = ramp(POT, (np.nan_to_num(v[ok]) / 100) ** 3).astype(np.uint8)
        img[ok, 3] = 235
    elif kind == "feasibility":
        gx, gy, img = blank()
        d, i = S.ctree.query(np.c_[gx.ravel() * KX, gy.ravel() * KY])
        inside = (d <= L_CELL * 0.75).reshape(gx.shape)
        p = S.cells.feasibility_pct.values[i].reshape(gx.shape) / 100
        veto = S.cells.blocked.values[i].reshape(gx.shape)
        img[inside, :3] = ramp(FEA, p[inside]).astype(np.uint8); img[inside, 3] = 225
        img[inside & veto] = (120, 70, 160, 235)
    elif kind == "verdict":
        gx, gy, img, v = potential_grid(m)
        hot = np.nan_to_num(v) >= GEO_PCT
        d, i = S.ctree.query(np.c_[gx.ravel() * KX, gy.ravel() * KY])
        p = S.cells.feasibility_pct.values[i].reshape(gx.shape)
        veto = S.cells.blocked.values[i].reshape(gx.shape)
        inside = (d <= L_CELL * 0.75).reshape(gx.shape)
        good = hot & inside & ~veto & (p >= FEAS_PCT)
        img[hot] = (224, 160, 64, 230)
        img[good] = (72, 200, 120, 240)
        img[~np.isnan(v) & ~hot] = (80, 80, 90, 90)
    else:
        raise HTTPException(404, "layer must be potential, feasibility or verdict")
    return to_png(img, RES_DEG)


@app.get("/layers/{kind}.png")
def layer(kind: str, mineral: str = "any"):
    return Response(layer_png(kind, mineral_arg(mineral)), media_type="image/png",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/layers/bounds")
def bounds():
    return dict(south=BOUNDS[1], west=BOUNDS[0], north=BOUNDS[3], east=BOUNDS[2])


@app.post("/reload")
def reload():
    S.load(); layer_png.cache_clear()
    return health()


# ---------------------------------------------------------------- UI
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse(HERE / "static" / "index.html")
