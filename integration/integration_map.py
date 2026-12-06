#!/usr/bin/env python3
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
    ax.text(74.52, 0.98, "SERI coverage starts 74.5°E", color="#4575b4", fontsize=8, transform=ax.get_xaxis_transform(), va="top")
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
