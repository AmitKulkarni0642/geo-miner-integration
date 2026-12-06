#!/usr/bin/env python3
"""
Explain the learned feasibility model cell by cell: for each factor, how much would this cell's feasibility rise
if that factor were typical for Karnataka (state average) instead of its actual value? The factor with the
biggest rise is the cell's main limiting factor. Writes seri_learned_out/cells_explained.csv.

    python integration/seri_learned_explain.py --dir seri_learned_out
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from seri_learned import FEATURES, Net, adjacency, feature_matrix   # noqa: E402

PLAIN = {"forest_share": "Forest cover", "protected_overlap": "Protected area overlap",
         "protected_dist": "Distance to protected area", "road_dist": "Distance to road",
         "rail_dist": "Distance to railway", "town_dist": "Distance to town",
         "settlement_pressure": "Settlement density", "econ": "SERI economics"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="seri_learned_out")
    a = ap.parse_args()
    d = Path(a.dir)
    cells = pd.read_csv(d / "cells.csv")
    cells["econ_v1"] = cells.econ_v1.fillna(cells.econ_v1.median())
    names = list(FEATURES)
    X = feature_matrix(cells, names)
    A = adjacency(cells)
    nets = []
    for sd in torch.load(d / "gcn_final.pt"):
        n = Net(X.shape[1], True); n.load_state_dict(sd); n.eval(); nets.append(n)

    def pred(Xm):
        Xt = torch.tensor(Xm, dtype=torch.float32)
        with torch.no_grad():
            return np.mean([torch.sigmoid(n(Xt, A)).numpy() for n in nets], axis=0)

    base = pred(X)
    gain = np.zeros((len(cells), len(names)))
    for j in range(len(names)):
        Xa = X.copy(); Xa[:, j] = 0.0                    # standardised features: 0 = state average
        gain[:, j] = pred(Xa) - base
    cells["feasibility_learned"] = base
    cells["feasibility_pct"] = pd.Series(base).rank(pct=True).values * 100
    for j, n in enumerate(names):
        cells["gain_" + n] = gain[:, j]
    best = gain.argmax(1)
    cells["limiting_factor"] = np.where(gain.max(1) > 0, [PLAIN[names[k]] for k in best], "None (all factors favourable)")
    cells.to_csv(d / "cells_explained.csv", index=False)
    print(cells.limiting_factor.value_counts().to_string())
    print(f"saved -> {d / 'cells_explained.csv'}")


if __name__ == "__main__":
    main()
