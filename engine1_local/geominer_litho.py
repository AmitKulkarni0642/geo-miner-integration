#!/usr/bin/env python3
"""
Geo-Miner: lithology layer (GSI 1:50K "Lithology 50 K" polygons) on the SAME 2 km cell grid as
geominer_woe_rf.py.

What it adds
  * 196 rock names -> 11 groups (rock name + age; fixed from deposit models, NOT from results):
      FE   iron formation & Fe-oxide rocks (BIF, BHQ, BMQ, ferruginous chert/phyllite, VTM)
      MN   manganiferous rocks (Mn phyllite, Mn chert, Mn iron quartzite)
      LAT  laterite / calcrete (regolith caps)
      MAF  mafic metavolcanics of the schist belts (metabasalt, amphibolite, chlorite schist...)
      UM   ultramafic rocks (meta-ultramafite, serpentinite, talc-tremolite schist, pyroxenite...)
      SCH  Archaean schist-belt metasediments & felsic volcanics (argillite, greywacke, phyllite,
           sericite schist, metarhyolite, felsite, conglomerate...)
      QZT  quartzites (incl. fuchsite / kyanite quartzite)
      QV   quartz vein / reef, quartz-carbonate rock
      DYK  dolerite, gabbro, norite, diorite and other mafic intrusives
      BAS  granite, gneiss, migmatite, charnockite, granulite (basement)
      COV  younger cover: Deccan basalt, Proterozoic Kaladgi/Bhima/Badami sediments, recent sediments
  * Per 2 km cell, rasterised at 125 m (16 x 16 sub-pixels per cell):
      L_<G>  fraction of the cell covered by group G          (U-Net input channels)
      P_<G>  1 if any polygon of group G touches the cell     (binary WoE evidence; keeps thin
                                                               units such as veins and BIF bands)
  * The lithology map is wall-to-wall, so the U-Net also gets real geology in cells that have no
    stream-sediment sample (previously all-zero there).
No labels are used anywhere in this file.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CELL, SUB = 2.0, 16
KX, KY = 111.32 * np.cos(np.radians(15)), 110.57       # same local km projection as the pipeline
BBOX = (74.0, 11.5, 78.7, 18.5)                        # same coarse box as load_stream
GROUPS = ["FE", "MN", "LAT", "MAF", "UM", "SCH", "QZT", "QV", "DYK", "BAS", "COV"]
GROUP_NAMES = {
    "FE": "Iron formation / Fe-oxide", "MN": "Manganiferous rocks", "LAT": "Laterite / calcrete",
    "MAF": "Mafic metavolcanics", "UM": "Ultramafic", "SCH": "Schist-belt metasediments & felsic volcanics",
    "QZT": "Quartzite", "QV": "Quartz vein / reef", "DYK": "Mafic dykes & intrusives",
    "BAS": "Granite-gneiss-granulite basement", "COV": "Younger cover (Deccan, Proterozoic basins, recent)",
}
# Binary WoE evidence per commodity (deposit-model choice, fixed before any run):
#   gold      : greenstone-hosted orogenic gold (Hutti, Kolar, Chitradurga belts)
#   iron      : BIF-hosted iron ore with lateritic caps (Sandur, Bababudan, Kudremukh)
#   manganese : Mn phyllite / Mn chert in schist belts, supergene enrichment in laterite
THIN = {"FE", "MN", "QV", "DYK", "UM", "QZT"}   # U-Net gets presence, not fraction, for these
WOE_LITHO = {"gold": ["MAF", "SCH", "QV"], "iron": ["FE", "LAT"], "manganese": ["MN", "FE", "LAT"]}

YOUNG_AGES = re.compile(r"MESOPROTEROZOIC|NEOPROTEROZOIC|CRETACEOUS|CENOZOIC|MEGHALAYAN|PLEISTOCENE")


def group_of(name, age):
    n = (name or "").upper().strip()
    a = (age or "").upper()
    if "MANGANIFEROUS" in n:
        return "MN"
    if any(k in n for k in ["BANDED IRON", "BANDED MAGNETITE", "BANDED HEMATITE", "BANDED FERRUGINOUS",
                             "MAGNETITE QUARTZITE", "GRUNERITE", "FERRUGINOUS", "TITANO-MAGNETITE", "BIRBIRITE"]):
        return "FE"
    if n in ("LATERITE", "CALCRETE"):
        return "LAT"
    if "QUARTZ VEIN" in n or n == "QUARTZ-CARBONATE ROCK":
        return "QV"
    if n in ("BASALT", "INTERTRAPPEAN", "INFRATRAPPEAN") or "(ACTIVE" in n or "(TERRACE)" in n:
        return "COV"
    if any(k in n for k in ["ULTRAMAFITE", "PYROXENITE", "SERPENTINITE", "DUNITE", "PERIDOTITE", "ULTRABASIC",
                             "TALC", "WEBSTERITE", "KIMBERLITE", "KOMATIITE"]):
        return "UM"
    if any(k in n for k in ["META-BASALT", "METABASALT", "AMPHIBOLITE", "META-ANDESITE", "META-VOLCANICS",
                             "CHLORITE SCHIST", "HORNBLENDE-ACTINOLITE", "HORNBLENDE SCHIST", "EPIDIORITE",
                             "PYRIBOLITE", "META-GABBRO", "META-DOLERITE", "HORNBLENDE-BIOTITE SCHIST",
                             "AGGLOMERATE"]) or n == "ANDESITE":
        return "MAF"
    if "GRANODIORITE" in n:
        return "BAS"
    if any(k in n for k in ["DOLERITE", "GABBRO", "NORITE", "DIORITE", "ANORTHOSITE"]):
        return "DYK"
    if "QUARTZITE" in n and "GRANULITE" not in n:
        return "QZT"
    sedlike = any(k in n for k in ["ARGILLITE", "GRAYWACKE", "PHYLLITE", "SHALE", "CONGLOMERATE", "ARENITE",
                                    "SANDSTONE", "SILTSTONE", "LIMESTONE", "DOLOMITE", "CHERT", "BRECCIA",
                                    "QUARTZWACKE", "MARBLE", "CARBONATE SCHIST"])
    if sedlike and YOUNG_AGES.search(a):
        return "COV"
    if sedlike or any(k in n for k in ["SERICITE", "RHYOLITE", "RHYODACITE", "FELSITE", "QUARTZ PORPHYRY",
                                        "TUFF", "GRAPHITE-CHLORITE", "MICA SCHIST / SCHIST", "BIOTITE SCHIST"]):
        return "SCH"
    return "BAS"   # granites, gneisses, migmatites, charnockites, granulites, aluminous schists, syenite


def find_litho(root):
    root = Path(root)
    for pat in ["*Lithology*.shp", "*ithology*.shp", "*Lithology*.zip"]:
        hits = sorted(p for p in root.rglob(pat) if "_ags_" not in str(p))
        if hits:
            return hits[0]
    sys.exit(f"Could not find the Lithology 50 K shapefile (or its .zip) under {root}")


def load_polygons(path):
    import geopandas as gpd
    path = Path(path)
    src = f"zip://{path}" if path.suffix.lower() == ".zip" else str(path)
    if path.suffix.lower() == ".zip":
        import zipfile
        inner = [n for n in zipfile.ZipFile(path).namelist() if n.lower().endswith(".shp")][0]
        src = f"zip://{path}!{inner}"
    df = gpd.read_file(src, columns=["LITHOLOGIC", "AGE"])
    if df.crs is not None and df.crs.to_epsg() != 4326:
        df = df.to_crs(4326)
    df["grp"] = [group_of(n, a) for n, a in zip(df.LITHOLOGIC, df.AGE)]
    df["geometry"] = df.geometry.buffer(0) if (~df.is_valid).any() else df.geometry
    return df


class LithoGrid:
    """Group fractions and presence on the global 2 km cell grid (integer cx, cy as in make_cells)."""

    def __init__(self, path, cache=None):
        t0 = time.time()
        self.cx0 = int(np.floor(BBOX[0] * KX / CELL)) - 1
        self.cy0 = int(np.floor(BBOX[1] * KY / CELL)) - 1
        cx1 = int(np.ceil(BBOX[2] * KX / CELL)) + 1
        cy1 = int(np.ceil(BBOX[3] * KY / CELL)) + 1
        self.nx, self.ny = cx1 - self.cx0, cy1 - self.cy0
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            z = np.load(cache)
            self.frac, self.pres = z["frac"], z["pres"]
            print(f"lithology grid loaded from cache {cache}", flush=True)
            return
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        df = load_polygons(path)
        self.area_table = df.assign(km2=df.to_crs(32643).area / 1e6).groupby("grp").km2.sum().reindex(GROUPS)
        W, H = self.nx * SUB, self.ny * SUB
        tr = from_origin(self.cx0 * CELL / KX, (self.cy0 + self.ny) * CELL / KY, CELL / SUB / KX, CELL / SUB / KY)
        code = {gname: i + 1 for i, gname in enumerate(GROUPS)}
        # narrow units drawn last so a rare overlap never hides them
        order = df.grp.map({gname: i for i, gname in enumerate(["COV", "BAS", "SCH", "MAF", "UM", "QZT",
                                                                    "LAT", "DYK", "FE", "MN", "QV"])})
        df = df.iloc[np.argsort(order.values, kind="stable")]
        lab = rasterize(((geom, code[gr]) for geom, gr in zip(df.geometry, df.grp)), out_shape=(H, W),
                        transform=tr, fill=0, dtype="uint8")
        # (H, W) north-up -> per-cell counts, then to [cx, cy] indexing
        blocks = lab.reshape(self.ny, SUB, self.nx, SUB)
        frac = np.stack([(blocks == k).mean(axis=(1, 3)) for k in range(1, len(GROUPS) + 1)])
        pres = []
        for gname in GROUPS:
            sub = df[df.grp == gname]
            m = rasterize(((geom, 1) for geom in sub.geometry), out_shape=(H, W), transform=tr, fill=0,
                          dtype="uint8", all_touched=True)
            pres.append(m.reshape(self.ny, SUB, self.nx, SUB).max(axis=(1, 3)))
        pres = np.stack(pres)
        self.frac = frac[:, ::-1, :].transpose(0, 2, 1).astype(np.float32).copy()   # (G, nx, ny)
        self.pres = pres[:, ::-1, :].transpose(0, 2, 1).astype(np.uint8).copy()
        print(f"lithology: {len(df):,} polygons -> {len(GROUPS)} groups on {self.nx}x{self.ny} cells "
              f"of 2 km (125 m sub-pixels, {time.time()-t0:.0f}s)", flush=True)
        if cache:
            np.savez_compressed(cache, frac=self.frac, pres=self.pres)

    def _idx(self, cx, cy):
        ix, iy = np.asarray(cx) - self.cx0, np.asarray(cy) - self.cy0
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1), ok

    def add_to_cells(self, c):
        """Adds L_<G> (fraction) and P_<G> (presence) columns to a cell table in place."""
        ix, iy, ok = self._idx(c.cx.values, c.cy.values)
        for k, gname in enumerate(GROUPS):
            c["L_" + gname] = np.where(ok, self.frac[k, ix, iy], 0.0)
            c["P_" + gname] = np.where(ok, self.pres[k, ix, iy], 0).astype(int)
        return c

    def unet_channels(self, cx_min, cy_min, nx, ny, groups=GROUPS):
        """U-Net input: fraction for broad units, presence (0/1) for thin units (THIN), which are
        narrower than a 2 km cell and would otherwise show up as ~0 fractions."""
        f = self.window(cx_min, cy_min, nx, ny, groups, self.frac)
        p = self.window(cx_min, cy_min, nx, ny, groups, self.pres)
        thin = np.array([gname in THIN for gname in groups])
        f[thin] = p[thin]
        return f

    def window(self, cx_min, cy_min, nx, ny, groups=GROUPS, arr=None):
        """Fractions for a raster window whose pixel (0, 0) is cell (cx_min, cy_min): (len(groups), nx, ny)."""
        arr = self.frac if arr is None else arr
        out = np.zeros((len(groups), nx, ny), np.float32)
        ox, oy = cx_min - self.cx0, cy_min - self.cy0
        xs, ys = max(0, -ox), max(0, -oy)
        xe, ye = min(nx, self.nx - ox), min(ny, self.ny - oy)
        for j, gname in enumerate(groups):
            k = GROUPS.index(gname)
            out[j, xs:xe, ys:ye] = arr[k, ox + xs:ox + xe, oy + ys:oy + ye]
        return out
