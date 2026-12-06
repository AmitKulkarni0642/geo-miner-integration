# ================= Geo-Miner integration: Engine 1 candidates -> SERI gate -> map =================
# Paste as the LAST cell of geominer_full_pipeline_kaggle.ipynb. Needs Internet ON (downloads SERI data from GitHub).
# Fast path: in the RUN cell set everything to False except 'final_shortlist' (about 10 min), then Run All.
import urllib.request, subprocess, sys
from pathlib import Path
INT = Path(WORKING) / 'integration'; INT.mkdir(exist_ok=True)
SERI_CSV = INT / 'karnataka_master_data.csv'
urllib.request.urlretrieve('https://raw.githubusercontent.com/anuraggsharmaaaa/SERI/main/data/karnataka_master_data.csv', SERI_CSV)
(INT / 'seri_gate.py').write_text(r'''#!/usr/bin/env python3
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
''')
(INT / 'integration_map.py').write_text(r'''#!/usr/bin/env python3
"""
Geo-Miner integration map: U-Net score (background) + candidate zones coloured by the SERI decision.

    python integration_map.py --integrated-dir <folder with integrated_*.csv> [--scores-dir <folder with scores_*.csv>]
                              --out-dir <folder>
Background is drawn only if Engine 1's scores_<mineral>.csv is found (cell index cx, cy -> lon/lat).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KX, KY, CELL = 111.32 * np.cos(np.radians(15)), 110.57, 2.0
STYLE = {  # decision -> (marker colour, label)
    "KNOWN DEPOSIT": ("#7f7f7f", "known deposit (model hit)"),
    "MINABLE TARGET": ("#1a9850", "minable target (low SERI risk)"),
    "PROSPECTIVE ZONE": ("#d73027", "prospective zone (not minable now)"),
    "NO SERI DATA": ("#4575b4", "no SERI data"),
}


def draw(mineral, res, scores, out):
    fig, ax = plt.subplots(figsize=(9, 11))
    if scores is not None:
        lon, lat = (scores.cx + 0.5) * CELL / KX, (scores.cy + 0.5) * CELL / KY
        sc = ax.scatter(lon, lat, c=scores.unet_pct, s=2.2, marker="s", cmap="YlOrBr", vmin=0.5, vmax=1, linewidths=0)
        fig.colorbar(sc, ax=ax, shrink=0.5, label="U-Net score percentile (shown from 50th)")
    for dec, (col, lab) in STYLE.items():
        t = res[res.decision == dec]
        if len(t):
            ax.scatter(t.lon, t.lat, s=180, facecolors="none", edgecolors=col, lw=2.2, label=f"{lab} ({len(t)})")
    for _, r in res[res.decision == "MINABLE TARGET"].head(15).iterrows():
        ax.annotate(str(int(r["rank"])), (r.lon, r.lat), xytext=(6, 6), textcoords="offset points",
                    fontsize=9, weight="bold", color=STYLE["MINABLE TARGET"][0])
    ax.axvline(74.5, color="#4575b4", ls=":", lw=1)
    ax.text(74.52, 18.45, "SERI coverage starts 74.5°E", color="#4575b4", fontsize=8)
    ax.set(xlabel="Longitude (E)", ylabel="Latitude (N)",
           title=f"{mineral.capitalize()}: U-Net candidate zones gated by SERI feasibility\n"
                 "circle = 5 km candidate zone; numbers = U-Net rank of minable targets")
    ax.set_aspect(1 / np.cos(np.radians(15)))
    ax.legend(loc="lower left", fontsize=8)
    f = Path(out) / f"integration_map_{mineral}.png"
    fig.savefig(f, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--integrated-dir", required=True)
    ap.add_argument("--scores-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    out = Path(a.out_dir or a.integrated_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.integrated_dir).glob("integrated_*.csv")):
        m = f.stem.replace("integrated_", "")
        sp = Path(a.scores_dir) / f"scores_{m}.csv" if a.scores_dir else None
        scores = pd.read_csv(sp) if sp and sp.exists() else None
        print("saved", draw(m, pd.read_csv(f), scores, out))


if __name__ == "__main__":
    main()
''')
FINAL = OUT / 'final'
assert list(FINAL.glob('candidates_*.csv')), 'run the final_shortlist step first (RUN["final_shortlist"] = True)'
run(INT / 'seri_gate.py', ['--engine1-dir', FINAL, '--seri-csv', SERI_CSV, '--out-dir', INT], cwd=INT)
run(INT / 'integration_map.py', ['--integrated-dir', INT, '--scores-dir', FINAL], cwd=INT)
from IPython.display import display, Image
import pandas as pd
display(pd.read_csv(INT / 'integration_summary.csv'))
for f in sorted(INT.glob('integration_map_*.png')):
    display(Image(filename=str(f), width=700))
print('Download these from', INT, ': integrated_*.csv, integration_summary.csv, integration_map_*.png')
print('Also download', FINAL, ': candidates_*.csv, scores_*.csv')
