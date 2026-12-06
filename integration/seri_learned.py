#!/usr/bin/env python3
"""
SERI-L: a feasibility model LEARNED from where mining actually happens, instead of hand-set weights.

  cells     Karnataka split into 5 km cells (centre inside the state boundary)
  features  per cell, measured from real map data by seri_compute.SeriV2: forest share, protected-area overlap
            and distance, road / rail / town distance, settlement pressure, SERI economics
  label     1 if the cell contains at least one real mine or quarry (seri_v2_data/mine_sites.csv), else 0.
            0 means "no mine mapped", not "cannot be mined" (OSM is incomplete) -> scored by ranking metrics.
  graph     every cell linked to its 8 neighbours, so the GCN sees each cell's surroundings
  test      spatial block cross-validation: 50 km blocks dealt into 5 folds; a model never trains on cells
            inside or within 5 km of the test blocks. All settings are fixed up front (no tuning on test).

Models compared on the same folds:
  SERI v1 hand weights (original SERI_Target), SERI v2 hand weights (same weights, real map factors),
  roads-only (circularity check), logistic regression, random forest, MLP (same net as GCN minus the graph),
  GCN, GCN without road/rail features, and GCN without SERI's (unexplained) economics column.

    python integration/seri_learned.py --out seri_learned_out
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.path import Path as Poly
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from seri_compute import KX, KY, SeriV2, load_elements, rings_of   # noqa: E402

CELL = 5.0            # km
BLOCK = 50.0          # km, spatial test blocks
BUFFER = 5.0          # km, training cells this close to a test block are dropped
FOLDS, SEEDS = 5, 3
HIDDEN, DROPOUT, EPOCHS, LR, WD = 32, 0.3, 300, 0.01, 5e-4

FEATURES = {          # name -> (column from SeriV2.score, log-transform?)
    "forest_share": ("forest_cover_pct", False),
    "protected_overlap": ("protected_overlap_pct", False),
    "protected_dist": ("protected_dist_km", True),
    "road_dist": ("road_km", True),
    "rail_dist": ("rail_km", True),
    "town_dist": ("nearest_town_km", True),
    "settlement_pressure": ("settlement_pressure", True),
    "econ": ("econ_v1", False),
}
TRANSPORT = ["road_dist", "rail_dist"]


# ---------------------------------------------------------------- data
def build_cells(osm_dir, seri_csv):
    osm = Path(osm_dir)
    rings = sorted((r for e in load_elements(osm / "osm_state.json") for r in rings_of(e)), key=len, reverse=True)
    state = Poly(np.array(rings[0]))
    xs = np.arange(74.0 * KX, 78.7 * KX, CELL); ys = np.arange(11.5 * KY, 18.5 * KY, CELL)
    gx, gy = np.meshgrid(xs + CELL / 2, ys + CELL / 2)
    gx, gy = gx.ravel(), gy.ravel()
    keep = state.contains_points(np.c_[gx / KX, gy / KY])
    cells = pd.DataFrame(dict(x=gx[keep], y=gy[keep]))
    cells["lon"], cells["lat"] = cells.x / KX, cells.y / KY

    S = SeriV2(osm_dir, seri_csv)
    f = S.score(cells.lon.values, cells.lat.values)
    cells = pd.concat([cells, f.reset_index(drop=True)], axis=1)
    cells["econ_v1"] = cells.econ_v1.fillna(cells.econ_v1.median())

    # SERI v1 original score per cell (median of its points within half a cell diagonal), for comparison
    s = pd.read_csv(seri_csv).dropna(subset=["Longitude", "Latitude", "SERI_Target"])
    t = cKDTree(np.c_[s.Longitude * KX, s.Latitude * KY])
    idx = t.query_ball_point(cells[["x", "y"]].values, CELL * 0.71)
    cells["seri_v1"] = [np.median(s.SERI_Target.values[i]) if i else np.nan for i in idx]

    # labels: any mapped mine / quarry inside the cell
    m = pd.read_csv(osm / "mine_sites.csv")
    mx, my = m.lon * KX, m.lat * KY
    cid = {(int(round((x - xs[0]) / CELL)), int(round((y - ys[0]) / CELL))): k
           for k, (x, y) in enumerate(zip(cells.x - CELL / 2, cells.y - CELL / 2))}
    n_sites = np.zeros(len(cells), int)
    for x, y in zip(mx, my):
        k = cid.get((int(np.floor((x - xs[0]) / CELL)), int(np.floor((y - ys[0]) / CELL))))
        if k is not None:
            n_sites[k] += 1
    cells["mine_sites"] = n_sites
    cells["label"] = (n_sites > 0).astype(int)
    return cells


def feature_matrix(cells, names):
    cols = []
    for n in names:
        col, lg = FEATURES[n]
        v = cells[col].astype(float).values
        cols.append(np.log1p(v) if lg else v)
    X = np.column_stack(cols)
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def adjacency(cells):
    t = cKDTree(cells[["x", "y"]].values)
    pairs = t.query_pairs(CELL * 1.5, output_type="ndarray")          # 8 neighbours on the 5 km grid
    n = len(cells)
    i = np.r_[pairs[:, 0], pairs[:, 1], np.arange(n)]
    j = np.r_[pairs[:, 1], pairs[:, 0], np.arange(n)]                  # + self loops
    deg = np.bincount(i, minlength=n).astype(np.float32)
    w = 1.0 / np.sqrt(deg[i] * deg[j])
    return torch.sparse_coo_tensor(np.vstack([i, j]), w.astype(np.float32), (n, n)).coalesce()


def folds(cells, seed=0):
    bx = np.floor(cells.x / BLOCK).astype(int); by = np.floor(cells.y / BLOCK).astype(int)
    blocks = pd.Series(list(zip(bx, by)))
    ub = sorted(set(blocks))
    rng = np.random.default_rng(seed); rng.shuffle(ub)
    fmap = {b: k % FOLDS for k, b in enumerate(ub)}
    fold = blocks.map(fmap).values
    # buffer: distance from each cell to the nearest cell of a different fold's block
    xy = cells[["x", "y"]].values
    out = []
    for k in range(FOLDS):
        test = fold == k
        d, _ = cKDTree(xy[test]).query(xy)
        train = (~test) & (d > BUFFER + 1e-6)
        out.append((train, test))
    return out


# ---------------------------------------------------------------- models
class Net(nn.Module):
    def __init__(self, d, graph):
        super().__init__()
        self.graph = graph
        self.l1, self.l2 = nn.Linear(d, HIDDEN), nn.Linear(HIDDEN, 1)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, X, A):
        h = self.l1(X)
        if self.graph:
            h = torch.sparse.mm(A, h)
        h = self.drop(torch.relu(h))
        h = self.l2(h)
        if self.graph:
            h = torch.sparse.mm(A, h)
        return h.squeeze(1)


def train_net(X, A, y, train, graph, seed):
    torch.manual_seed(seed)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    tr = torch.tensor(train)
    net = Net(X.shape[1], graph)
    pos = yt[tr].sum().clamp(min=1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=(tr.sum() - pos) / pos)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        net.train(); opt.zero_grad()
        loss = lossf(net(Xt, A)[tr], yt[tr]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xt, A)).numpy(), net


def metrics(y, s):
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    top = s >= np.quantile(s, 0.8)
    return dict(auc=roc_auc_score(y, s), avg_precision=average_precision_score(y, s),
                mines_in_top20=y[top].sum() / max(y.sum(), 1), base_rate=y.mean(), n=len(y))


def run(cells, A):
    y = cells.label.values
    all_f = list(FEATURES)
    no_tr = [f for f in all_f if f not in TRANSPORT]
    no_econ = [f for f in all_f if f != "econ"]            # SERI's econ column is the one input we cannot explain
    X_all, X_notr, X_noec = feature_matrix(cells, all_f), feature_matrix(cells, no_tr), feature_matrix(cells, no_econ)
    F = folds(cells)
    oof = {k: np.full(len(cells), np.nan) for k in
           ["SERI v1 (original, hand weights)", "SERI v2 (hand weights, real map)", "Roads only",
            "Logistic regression", "Random forest", "MLP (no graph)", "GCN", "GCN without roads/rail", "GCN without SERI econ"]}
    for k, (tr, te) in enumerate(F):
        t0 = time.time()
        oof["SERI v1 (original, hand weights)"][te] = -cells.seri_v1.values[te]       # lower risk = more minable
        oof["SERI v2 (hand weights, real map)"][te] = -cells.seri_v2.values[te]
        oof["Roads only"][te] = -cells.road_km.values[te]
        lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_all[tr], y[tr])
        oof["Logistic regression"][te] = lr.predict_proba(X_all[te])[:, 1]
        rf = RandomForestClassifier(500, min_samples_leaf=5, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=0).fit(X_all[tr], y[tr])
        oof["Random forest"][te] = rf.predict_proba(X_all[te])[:, 1]
        for name, X, g in [("MLP (no graph)", X_all, False), ("GCN", X_all, True),
                           ("GCN without roads/rail", X_notr, True), ("GCN without SERI econ", X_noec, True)]:
            p = np.mean([train_net(X, A, y, tr, g, 100 * k + s)[0] for s in range(SEEDS)], axis=0)
            oof[name][te] = p[te]
        print(f"  fold {k + 1}/{FOLDS}: train {tr.sum()} cells ({y[tr].sum()} with mines), "
              f"test {te.sum()} ({y[te].sum()})  {time.time() - t0:.0f}s", flush=True)
    return oof, F


def importance(cells, A):
    """Final GCN on all cells; importance = drop in AUC when one feature is shuffled."""
    y = cells.label.values; X = feature_matrix(cells, list(FEATURES))
    allc = np.ones(len(cells), bool)
    nets = [train_net(X, A, y, allc, True, 900 + s)[1] for s in range(SEEDS)]
    def pred(Xm):
        Xt = torch.tensor(Xm, dtype=torch.float32)
        with torch.no_grad():
            return np.mean([torch.sigmoid(n(Xt, A)).numpy() for n in nets], axis=0)
    p = pred(X); base = roc_auc_score(y, p)
    rng = np.random.default_rng(0); imp = {}
    for j, n in enumerate(FEATURES):
        Xs = X.copy(); Xs[:, j] = rng.permutation(Xs[:, j])
        imp[n] = base - roc_auc_score(y, pred(Xs))
    return p, nets, imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm-dir", default="seri_v2_data")
    ap.add_argument("--seri-csv", default="SERI/data/karnataka_master_data.csv")
    ap.add_argument("--out", default="seri_learned_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cells = build_cells(a.osm_dir, a.seri_csv)
    A = adjacency(cells)
    print(f"{len(cells)} cells of {CELL:g} km, {cells.label.sum()} contain a mapped mine "
          f"({cells.label.mean():.1%}); graph edges {A._nnz() - len(cells)}", flush=True)

    oof, F = run(cells, A)
    y = cells.label.values
    res = pd.DataFrame([dict(model=k, **metrics(y, v)) for k, v in oof.items()]).round(3)
    print("\nOut-of-region test (each cell scored by a model that never trained on its region):")
    print(res.to_string(index=False))
    res.to_csv(out / "comparison.csv", index=False)

    p, nets, imp = importance(cells, A)
    cells["feasibility_learned"] = p
    for k, v in oof.items():
        cells["oof_" + k.split(" (")[0].lower().replace(" ", "_").replace("/", "_")] = v
    cells.to_csv(out / "cells.csv", index=False)
    torch.save([n.state_dict() for n in nets], out / "gcn_final.pt")
    imp = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    print("\nWhat the final GCN relies on (AUC drop when the feature is scrambled):")
    for k, v in imp.items():
        print(f"  {k:20s} {v:+.3f}")
    (out / "meta.json").write_text(json.dumps(dict(
        cells=len(cells), cell_km=CELL, positives=int(y.sum()), block_km=BLOCK, buffer_km=BUFFER, folds=FOLDS,
        seeds=SEEDS, hidden=HIDDEN, dropout=DROPOUT, epochs=EPOCHS, lr=LR, weight_decay=WD,
        features=list(FEATURES), importance=imp, runtime_s=round(time.time() - t0)), indent=2))
    print(f"\nsaved -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
