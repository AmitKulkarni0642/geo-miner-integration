#!/usr/bin/env python3
"""
Geo-Miner integration: Engine 1 (U-Net + lithology) -> SERI feasibility gate.

Data flow
  1. Engine 1 (final_shortlist.py) writes candidates_<mineral>.csv: ranked candidate zones (peak lat/lon,
     5 km radius) classed KNOWN / BROWNFIELD / GREENFIELD by distance to the nearest known occurrence.
  2. KNOWN zones already hold a deposit -> passed through, not sent to SERI.
  3. BROWNFIELD / GREENFIELD zones are the U-Net's "false positives" (high score, no known deposit) -> sent to SERI.
     SERI points (karnataka_master_data.csv) within RADIUS_KM of the zone's peak are pooled; the zone's risk is the
     median SERI_Target of those points (SERI_Target: 0 = lowest risk, 1 = highest).
  4. Decision:
       MINABLE TARGET     zone risk <= threshold      -> recommend for follow-up exploration
       PROSPECTIVE ZONE   zone risk  > threshold      -> geologically promising, not minable under current constraints
       NO SERI DATA       no SERI point within radius  -> cannot be judged (outside SERI coverage)
     threshold = quantile `--minable-quantile` (default 0.33, i.e. SERI's own "Prime" tier) of SERI_Target over all
     SERI points, so it is fixed by SERI's data, not tuned on Engine 1 results.

Usage
  python seri_gate.py --engine1-dir <folder with candidates_*.csv> --seri-csv <karnataka_master_data.csv> --out-dir out
  Options: --minerals gold iron manganese   --radius-km 5   --minable-quantile 0.33
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

KX, KY = 111.32 * np.cos(np.radians(15)), 110.57   # same local km projection as Engine 1
RISKS = ["Nature_Risk", "Cult_Risk", "Econ_Risk", "Logistics_Risk"]
AHP = {"Nature_Risk": 0.35, "Cult_Risk": 0.35, "Econ_Risk": 0.15, "Logistics_Risk": 0.15}  # SERI's stated weights
NEW = {"BROWNFIELD", "GREENFIELD"}


def load_seri(path):
    s = pd.read_csv(path)
    need = ["Longitude", "Latitude", "SERI_Target"] + RISKS
    miss = [c for c in need if c not in s.columns]
    if miss:
        raise SystemExit(f"SERI file is missing columns: {miss}")
    s = s.dropna(subset=need).reset_index(drop=True)
    return s, cKDTree(np.c_[s.Longitude * KX, s.Latitude * KY])


def gate(cands, seri, tree, thr, radius):
    rows = []
    for _, c in cands.iterrows():
        r = c.to_dict()
        if c["category"] not in NEW:
            r.update(decision="KNOWN DEPOSIT", seri_points=0)
            rows.append(r)
            continue
        idx = tree.query_ball_point([c["lon"] * KX, c["lat"] * KY], radius + 1e-9)
        r["seri_points"] = len(idx)
        if not idx:
            r["decision"] = "NO SERI DATA"
            rows.append(r)
            continue
        p = seri.iloc[idx]
        risk = float(p.SERI_Target.median())
        comp = {k: float(p[k].median()) for k in RISKS}
        r.update(seri_risk=round(risk, 3), seri_risk_max=round(float(p.SERI_Target.max()), 3),
                 share_points_minable=round(float((p.SERI_Target <= thr).mean()), 2),
                 **{k.lower(): round(v, 3) for k, v in comp.items()},
                 main_risk_driver=max(comp, key=lambda k: AHP[k] * comp[k]).replace("_Risk", ""),
                 decision="MINABLE TARGET" if risk <= thr else "PROSPECTIVE ZONE")
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine1-dir", required=True)
    ap.add_argument("--seri-csv", required=True)
    ap.add_argument("--out-dir", default="integration_out")
    ap.add_argument("--minerals", nargs="+", default=["gold", "iron", "manganese"])
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--minable-quantile", type=float, default=0.33)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seri, tree = load_seri(a.seri_csv)
    thr = float(seri.SERI_Target.quantile(a.minable_quantile))
    print(f"SERI: {len(seri):,} points; minable threshold = SERI_Target <= {thr:.3f} "
          f"(quantile {a.minable_quantile}); radius {a.radius_km} km")
    summary = []
    for m in a.minerals:
        f = Path(a.engine1_dir) / f"candidates_{m}.csv"
        if not f.exists():
            print(f"  {m}: {f.name} not found, skipped")
            continue
        res = gate(pd.read_csv(f), seri, tree, thr, a.radius_km)
        res.to_csv(out / f"integrated_{m}.csv", index=False)
        counts = res.decision.value_counts().to_dict()
        summary.append(dict(mineral=m, candidates=len(res), **counts))
        print(f"\n== {m}: {len(res)} candidates -> {counts}")
        cols = [c for c in ["rank", "category", "lat", "lon", "unet_pct", "seri_risk", "main_risk_driver", "decision"]
                if c in res.columns]
        print(res[res.category.isin(NEW)][cols].head(15).to_string(index=False))
    if summary:
        pd.DataFrame(summary).fillna(0).to_csv(out / "integration_summary.csv", index=False)
        print(f"\nsaved integrated_*.csv and integration_summary.csv -> {out}")


if __name__ == "__main__":
    main()
