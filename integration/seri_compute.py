#!/usr/bin/env python3
"""
SERI v2: feasibility computed from raw map data (OpenStreetMap), not read from a precomputed table.

For any location (a U-Net candidate zone = 5 km circle around its peak, or a single point) it computes:
  Nature     share of the circle covered by mapped forest; distance to the nearest protected area
             (wildlife sanctuary / national park / reserve). Circle overlapping a protected area -> hard veto.
  Culture    settlement pressure inside the circle (city 10, town 4, village 1, hamlet 0.3 per settlement)
             and distance to the nearest town/city.
  Logistics  distance from the zone peak to the nearest road (motorway..tertiary) and railway.
  Economics  the one layer SERI v2 cannot rebuild from public data: taken from SERI v1 (median within the circle).
Score = 0.35 N + 0.35 C + 0.15 E + 0.15 L   (SERI's stated AHP weights, no squaring).
Minable threshold = lowest-third (quantile 0.33) of the same score computed on a statewide 5 km grid, so the cut
is fixed by the state's own distribution, not by the candidates.

All layers are rasterised once onto a 250 m grid (local km projection, same as Engine 1) and cached.

    python integration/seri_compute.py --engine1-dir geominer_output/engine1 --osm-dir seri_v2_data \
        --seri-csv SERI/data/karnataka_master_data.csv --out-dir geominer_output/final_v2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

KX, KY = 111.32 * np.cos(np.radians(15)), 110.57
RES = 0.25                                   # km per raster pixel
BBOX = (74.0, 11.5, 78.7, 18.5)
W = {"nature": 0.35, "culture": 0.35, "econ": 0.15, "logistics": 0.15}
PLACE_W = {"city": 10.0, "town": 4.0, "village": 1.0, "hamlet": 0.3}
NEW = {"BROWNFIELD", "GREENFIELD"}


# ------------------------------------------------------------------ OSM json -> geometry
def load_elements(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["elements"]


def rings_of(el):
    """Closed rings (lon, lat arrays) of a way or a multipolygon relation (outer members only)."""
    if el["type"] == "way" and "geometry" in el:
        g = el["geometry"]
        if len(g) >= 4 and g[0] == g[-1]:
            yield np.array([[p["lon"], p["lat"]] for p in g])
    elif el["type"] == "relation":
        outers = [m for m in el.get("members", []) if m.get("role") in ("outer", "") and "geometry" in m]
        # stitch member ways into closed rings
        segs = [np.array([[p["lon"], p["lat"]] for p in m["geometry"]]) for m in outers if len(m["geometry"]) >= 2]
        while segs:
            ring = segs.pop(0)
            changed = True
            while not np.allclose(ring[0], ring[-1]) and changed:
                changed = False
                for i, s in enumerate(segs):
                    if np.allclose(ring[-1], s[0]):
                        ring = np.vstack([ring, s[1:]]); segs.pop(i); changed = True; break
                    if np.allclose(ring[-1], s[-1]):
                        ring = np.vstack([ring, s[::-1][1:]]); segs.pop(i); changed = True; break
            if len(ring) >= 4 and np.allclose(ring[0], ring[-1]):
                yield ring


def line_points(elements, step_km=0.2):
    """Densified points along every way (km coordinates), for nearest-distance queries."""
    pts = []
    for el in elements:
        g = el.get("geometry")
        if not g or len(g) < 2:
            continue
        xy = np.array([[p["lon"] * KX, p["lat"] * KY] for p in g])
        for a, b in zip(xy[:-1], xy[1:]):
            n = max(int(np.hypot(*(b - a)) / step_km), 1)
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        pts.append(xy[-1:])
    return np.vstack(pts) if pts else np.zeros((0, 2))


# ------------------------------------------------------------------ rasters
class Grid:
    def __init__(self):
        self.x0, self.y0 = BBOX[0] * KX, BBOX[1] * KY
        self.nx = int(np.ceil((BBOX[2] - BBOX[0]) * KX / RES))
        self.ny = int(np.ceil((BBOX[3] - BBOX[1]) * KY / RES))

    def rasterize(self, rings):
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        from shapely.geometry import Polygon
        tr = from_origin(self.x0, self.y0 + self.ny * RES, RES, RES)
        shapes = []
        for r in rings:
            p = Polygon(np.c_[r[:, 0] * KX, r[:, 1] * KY])
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                shapes.append((p, 1))
        if not shapes:
            return np.zeros((self.ny, self.nx), np.uint8)
        return rasterize(shapes, out_shape=(self.ny, self.nx), transform=tr, fill=0, dtype="uint8")[::-1]  # row 0 = south

    def idx(self, x, y):
        return (np.clip(((y - self.y0) / RES).astype(int), 0, self.ny - 1),
                np.clip(((x - self.x0) / RES).astype(int), 0, self.nx - 1))


def disk(radius_km):
    r = int(round(radius_km / RES))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2 <= r ** 2).astype(np.float32)


class SeriV2:
    def __init__(self, osm_dir, seri_csv, radius_km=5.0, cache=None):
        osm = Path(osm_dir)
        self.r = radius_km
        self.G = Grid()
        cache = Path(cache) if cache else osm / f"seri_v2_rasters_r{radius_km:g}.npz"
        if cache.exists():
            z = np.load(cache)
            self.forest_frac, self.prot_frac, self.prot_dist = z["forest_frac"], z["prot_frac"], z["prot_dist"]
        else:
            forest = self.G.rasterize(r for el in load_elements(osm / "osm_forest.json") for r in rings_of(el))
            prot = self.G.rasterize(r for el in load_elements(osm / "osm_protected.json") for r in rings_of(el))
            k = disk(radius_km)
            self.forest_frac = ndimage.convolve(forest.astype(np.float32), k / k.sum(), mode="constant")
            self.prot_frac = ndimage.convolve(prot.astype(np.float32), k / k.sum(), mode="constant")
            self.prot_dist = (ndimage.distance_transform_edt(prot == 0) * RES).astype(np.float32)
            np.savez_compressed(cache, forest_frac=self.forest_frac, prot_frac=self.prot_frac, prot_dist=self.prot_dist)
        def pts(name):
            src, npy = osm / f"osm_{name}.json", osm / f"osm_{name}_points.npy"
            if not src.exists():
                return None
            if not npy.exists() or npy.stat().st_mtime < src.stat().st_mtime:
                np.save(npy, line_points(load_elements(src)).astype(np.float32))
            return cKDTree(np.load(npy))
        self.road_tree = pts("roads")
        self.rail_tree = pts("rail")
        pl = [(e["lon"] * KX, e["lat"] * KY, PLACE_W.get(e.get("tags", {}).get("place"), 0),
               e.get("tags", {}).get("place")) for e in load_elements(osm / "osm_places.json")]
        self.pl_xy = np.array([p[:2] for p in pl]); self.pl_w = np.array([p[2] for p in pl])
        self.pl_tree = cKDTree(self.pl_xy)
        tc = np.isin([p[3] for p in pl], ["city", "town"])
        self.town_tree = cKDTree(self.pl_xy[tc])
        s = pd.read_csv(seri_csv).dropna(subset=["Longitude", "Latitude", "Econ_Risk"])
        self.econ, self.econ_tree = s.Econ_Risk.values, cKDTree(np.c_[s.Longitude * KX, s.Latitude * KY])

    def score(self, lon, lat):
        """Vectorised: arrays of lon/lat -> DataFrame of factors, sub-scores, total, veto."""
        lon, lat = np.atleast_1d(lon).astype(float), np.atleast_1d(lat).astype(float)
        x, y = lon * KX, lat * KY
        iy, ix = self.G.idx(x, y)
        forest = self.forest_frac[iy, ix]; pfrac = self.prot_frac[iy, ix]; pdist = self.prot_dist[iy, ix]
        d_road, _ = self.road_tree.query(np.c_[x, y])
        d_rail = self.rail_tree.query(np.c_[x, y])[0] if self.rail_tree is not None else np.full(len(x), np.nan)
        d_town, _ = self.town_tree.query(np.c_[x, y])
        press = np.array([self.pl_w[i].sum() for i in self.pl_tree.query_ball_point(np.c_[x, y], self.r)])
        econ = np.array([np.median(self.econ[i]) if i else np.nan for i in self.econ_tree.query_ball_point(np.c_[x, y], self.r)])
        nature = np.maximum(forest, np.clip(1 - pdist / 10.0, 0, 1))           # forest cover, or within 10 km of a reserve
        culture = np.maximum(np.clip(press / 20.0, 0, 1), np.clip(1 - d_town / 10.0, 0, 1))
        rail_term = np.clip(d_rail / 50.0, 0, 1) if self.rail_tree is not None else np.zeros(len(x))
        logistics = 0.6 * np.clip(d_road / 15.0, 0, 1) + 0.4 * rail_term
        e = np.nan_to_num(econ, nan=0.0)
        total = W["nature"] * nature + W["culture"] * culture + W["econ"] * e + W["logistics"] * logistics
        return pd.DataFrame(dict(
            forest_cover_pct=np.round(100 * forest, 1), protected_overlap_pct=np.round(100 * pfrac, 1),
            protected_dist_km=np.round(pdist, 1), road_km=np.round(d_road, 1), rail_km=np.round(d_rail, 1),
            nearest_town_km=np.round(d_town, 1), settlement_pressure=np.round(press, 1),
            nature_v2=np.round(nature, 3), culture_v2=np.round(culture, 3), econ_v1=np.round(econ, 3),
            logistics_v2=np.round(logistics, 3), seri_v2=np.round(total, 4), protected_veto=pfrac > 0))

    def threshold(self, q=0.33, step_km=5.0):
        """Statewide reference: score on a 5 km grid over Karnataka's mapped settlements' extent."""
        xs = np.arange(BBOX[0] * KX, BBOX[2] * KX, step_km); ys = np.arange(BBOX[1] * KY, BBOX[3] * KY, step_km)
        gx, gy = np.meshgrid(xs, ys); gx, gy = gx.ravel(), gy.ravel()
        near, _ = self.pl_tree.query(np.c_[gx, gy])
        keep = near <= 10                                       # inside the state (within 10 km of some settlement)
        ref = self.score(gx[keep] / KX, gy[keep] / KY)
        return float(ref.seri_v2.quantile(q)), int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine1-dir", required=True)
    ap.add_argument("--osm-dir", default="seri_v2_data")
    ap.add_argument("--seri-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--minable-quantile", type=float, default=0.33)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    S = SeriV2(a.osm_dir, a.seri_csv, a.radius_km)
    thr, nref = S.threshold(a.minable_quantile)
    print(f"SERI v2 threshold: score <= {thr:.3f} (quantile {a.minable_quantile} of {nref} statewide 5 km grid points)")
    summary = []
    for m in ["gold", "iron", "manganese"]:
        f = Path(a.engine1_dir) / f"candidates_{m}.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        res = pd.concat([c.reset_index(drop=True), S.score(c.lon.values, c.lat.values)], axis=1)
        dec = np.where(~res.category.isin(NEW), "KNOWN DEPOSIT",
              np.where(res.protected_veto, "PROSPECTIVE ZONE",
              np.where(res.seri_v2 <= thr, "MINABLE TARGET", "PROSPECTIVE ZONE")))
        sub = res[["nature_v2", "culture_v2", "logistics_v2"]].mul([W["nature"], W["culture"], W["logistics"]])
        driver = sub.idxmax(axis=1).str.replace("_v2", "").str.capitalize()
        res["main_risk_driver"] = np.where(res.protected_veto, "Protected area", driver)
        res["decision"] = dec
        res.loc[res.decision == "KNOWN DEPOSIT", "main_risk_driver"] = None
        res.to_csv(out / f"integrated_{m}.csv", index=False)
        cnt = res.decision.value_counts().to_dict()
        summary.append(dict(mineral=m, candidates=len(res), **cnt))
        print(f"\n== {m}: {cnt}")
        cols = ["rank", "category", "lat", "lon", "unet_pct", "forest_cover_pct", "protected_dist_km", "road_km",
                "settlement_pressure", "seri_v2", "main_risk_driver", "decision"]
        print(res[res.category.isin(NEW)][cols].head(12).to_string(index=False))
    pd.DataFrame(summary).fillna(0).to_csv(out / "integration_summary.csv", index=False)
    (out / "seri_v2_meta.json").write_text(json.dumps(dict(threshold=thr, reference_points=nref, weights=W,
                                                            radius_km=a.radius_km, quantile=a.minable_quantile), indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
