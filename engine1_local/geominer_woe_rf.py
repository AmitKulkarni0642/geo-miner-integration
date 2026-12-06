#!/usr/bin/env python3
"""
Geo-Miner: occurrence-based WoE vs Random Forest baseline (gold, iron, manganese).

Usage (local or Kaggle):
    python geominer_woe_rf.py --input-dir /kaggle/input/<your-dataset> --out-dir /kaggle/working
Optional:
    --only gold|iron|manganese   run one commodity
    --layouts 10                 number of random block layouts for spatial CV (default 10)
    --trees 200                  RF trees (default 200)

Needs (searched recursively under --input-dir):
    *Stream_Sediments*.kmz   NGCM stream-sediment geochemistry
    *Minerals_Kar*.kml       NGDR occurrence points (Mineral field only)

Method summary (all choices are mine, none are optimised):
  * Duplicate rows dropped (ignoring OBJECTID); coordinates taken from KML geometry,
    NOT the attribute-table lat/lon (known to be wrong for some rows).
  * Au, As, Sb: 0 treated as "not reported" -> NaN, those samples are excluded.
  * 2 km cells, cell value = max of log10(element) over the cell's samples.
  * Occurrences: points of the same commodity merged within 2 km; each site assigned to the
    nearest populated cell within 3 km; those cells are positives, all other cells are
    unlabelled background (NOT confirmed barren).
  * Evidence classes: <=P50, P50-80, P80-95, >P95 of all populated cells (unsupervised).
  * Final TEST region: ~20% of the 50 km blocks, fixed once (shared by all commodities, chosen from
    block layout + positive counts only), never used for fitting, class edges or model choice.
  * Dev spatial CV (the other ~80%): 50 km blocks, 5 folds, random block layouts. Weights / models are fitted on
    training blocks only. Metric: share of held-out positive cells falling in the top 20% of
    held-out cells ("capture@20", chance = 0.20) plus AUC on pooled within-fold ranks.
  * The RF sees only geochemistry (no coordinates). Training negatives are randomly subsampled
    for speed; prediction is made for every held-out cell.
Limits: few clustered positive cells (30-50), no status/precision in NGDR file, no mine-
contamination check, iron/Mn signal may partly reflect lithology/laterite, rectangular
bounding box instead of an official state boundary.
"""
import argparse, io, re, sys, time, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
CELL, BLK, K = 2.0, 50.0, 5
QS = [0.5, 0.8, 0.95]
CL = ["<=P50", "P50-80", "P80-95", ">P95"]


# ------------------------------------------------------------------ loading
PM = re.compile(r"<Placemark[^>]*>(.*?)</Placemark>", re.S)
ROW = re.compile(r"<tr[^>]*>\s*<td>([^<]*)</td>\s*<td>([^<]*)</td>\s*</tr>")
COORD = re.compile(r"<coordinates>\s*([^<]*?)\s*</coordinates>", re.S)
SIMPLE = re.compile(r'<SimpleData name="([^"]+)">(.*?)</SimpleData>', re.S)


def read_kml_text(path):
    path = Path(path)
    if path.suffix.lower() == ".kmz":
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.lower().endswith(".kml")][0]
            return z.read(name).decode("utf-8", "replace")
    return path.read_text(encoding="utf-8", errors="replace")


def load_stream(kmz):
    txt = read_kml_text(kmz)
    rows = []
    for m in PM.finditer(txt):
        b = m.group(1)
        d = {k.strip(): v.strip() for k, v in ROW.findall(b)}
        c = COORD.search(b)
        if c:
            p = c.group(1).split()[0].split(",")
            d["_lon"], d["_lat"] = float(p[0]), float(p[1])
            rows.append(d)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("SAMPLENO", "TOPOSHEET"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "OBJECTID_1"]).copy()
    df = df[df._lat.between(11.5, 18.5) & df._lon.between(74.0, 78.7)]  # coarse box only
    for e in ["AU", "AS_", "SB"]:
        df[e] = df[e].where(df[e] > 0)  # 0 -> not reported
    df["x"], df["y"] = xy(df._lon.values, df._lat.values)
    return df


def load_minerals(kml):
    txt = read_kml_text(kml)
    rows = []
    for m in PM.finditer(txt):
        b = m.group(1)
        d = dict(SIMPLE.findall(b))
        c = COORD.search(b)
        if c and "Mineral" in d:
            p = c.group(1).split(",")
            rows.append((d["Mineral"].replace("&amp;", "&").strip(), float(p[0]), float(p[1])))
    mn = pd.DataFrame(rows, columns=["mineral", "lon", "lat"])
    mn["x"], mn["y"] = xy(mn.lon.values, mn.lat.values)
    return mn


def xy(lon, lat):  # simple local km projection, fine for 2 km cells at Karnataka latitudes
    return lon * 111.32 * np.cos(np.radians(15)), lat * 110.57


# ------------------------------------------------------------------ cells / labels
def make_cells(s, cols):
    s = s.copy()
    s["cx"], s["cy"] = (s.x // CELL).astype(int), (s.y // CELL).astype(int)
    for c in cols:
        s[c] = np.log10(s[c])
    c = s.groupby(["cx", "cy"])[cols].max().reset_index()
    c["x"], c["y"] = (c.cx + 0.5) * CELL, (c.cy + 0.5) * CELL
    return c


def merge_sites(mn, names):
    g = mn[mn.mineral.isin(names)].reset_index(drop=True)
    n = len(g)
    pr = cKDTree(g[["x", "y"]].values).query_pairs(2.0, output_type="ndarray")
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    g["grp"] = lab
    return n, g.groupby("grp")[["x", "y"]].mean().reset_index(drop=True)


def label_cells(c, st):
    d, i = cKDTree(c[["x", "y"]].values).query(st[["x", "y"]].values)
    ok = d <= 3.0
    c["pos"] = 0
    c.loc[np.unique(i[ok]), "pos"] = 1
    return len(st), int(ok.sum())


def classify(c, cols, ref=None):
    """Class edges (P50/80/95) come from `ref` rows (dev cells) only; no labels involved."""
    ref = c if ref is None else ref
    for e in cols:
        c[e + "_k"] = np.digitize(c[e].values, ref[e].quantile(QS).values)


# ------------------------------------------------------------------ WoE
def woe_table(c, e, idx):
    p = c.pos.values[idx] == 1
    k = c[e + "_k"].values[idx]
    Np, Nn = p.sum(), (~p).sum()
    rows = []
    for j in range(4):
        a, b = ((k == j) & p).sum(), ((k == j) & ~p).sum()
        Wp = np.log(((a + .5) / (Np + 1)) / ((b + .5) / (Nn + 1)))
        Wm = np.log(((Np - a + .5) / (Np + 1)) / ((Nn - b + .5) / (Nn + 1)))
        sd = np.sqrt(1 / (a + .5) + 1 / (Np - a + .5) + 1 / (b + .5) + 1 / (Nn - b + .5))
        rows.append((CL[j], a, a + b, Wp, Wp - Wm, (Wp - Wm) / sd))
    return pd.DataFrame(rows, columns=["class", "pos_cells", "cells", "W+", "contrast", "C/s"])


# ------------------------------------------------------------------ spatial CV
def make_folds(c, seed):
    rng = np.random.default_rng(seed)
    ox, oy = rng.uniform(0, BLK, 2)
    b = (((c.x + ox) // BLK).astype(int).astype(str) + "_" + ((c.y + oy) // BLK).astype(int).astype(str)).tolist()
    ub = np.array(sorted(set(b)), dtype=object)
    rng.shuffle(ub)
    fm = dict(zip(ub, np.arange(len(ub)) % K))
    return np.array([fm[x] for x in b])


def score_pooled(c, pct):
    v = ~np.isnan(pct)
    y = c.pos.values[v]
    return (pct[v][y == 1] >= .8).mean(), roc_auc_score(y, pct[v])


def cv_woe(c, layers, seed):
    f = make_folds(c, seed)
    pct = np.full(len(c), np.nan)
    for j in range(K):
        tr, te = np.where(f != j)[0], np.where(f == j)[0]
        if c.pos.values[te].sum() == 0 or c.pos.values[tr].sum() < 3:
            continue
        sc = np.zeros(len(te))
        for e in layers:
            sc += woe_table(c, e, tr)["W+"].values[c[e + "_k"].values[te]]
        pct[te] = pd.Series(sc).rank(pct=True).values
    return score_pooled(c, pct)


def cv_rf(c, feats, seed, trees, neg_keep=8000):
    f = make_folds(c, seed)
    X, y = c[feats].values, c.pos.values
    rng = np.random.default_rng(1000 + seed)
    pct = np.full(len(c), np.nan)
    imp = np.zeros(len(feats))
    for j in range(K):
        tr, te = np.where(f != j)[0], np.where(f == j)[0]
        if y[te].sum() == 0 or y[tr].sum() < 3:
            continue
        pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
        neg = rng.choice(neg, min(neg_keep, len(neg)), replace=False)
        idx = np.concatenate([pos, neg])
        m = RandomForestClassifier(trees, min_samples_leaf=5, max_features="sqrt", max_depth=8,
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        m.fit(X[idx], y[idx])
        pct[te] = pd.Series(m.predict_proba(X[te])[:, 1]).rank(pct=True).values
        imp += m.feature_importances_
    return score_pooled(c, pct), pd.Series(imp / max(imp.sum(), 1e-9), index=feats)


# ------------------------------------------------------------------ commodity runs
OTHER = ["CU", "PB", "ZN", "NI", "CR", "CO", "FE2O3", "MNO"]
IRON_NEED = ["FE2O3", "V", "TIO2", "MNO", "CU", "PB", "ZN", "NI", "CR", "CO"]
JOBS = {
    "gold": dict(names=["GOLD", "GOLD ORE"], need=["AU", "AS_", "SB"] + OTHER, key=["AU", "AS_", "SB"],
                 woe={"Au": ["AU"], "As": ["AS_"], "Au+As": ["AU", "AS_"], "Au+As+Sb": ["AU", "AS_", "SB"]}),
    "iron": dict(names=["IRON ORE"], need=IRON_NEED, key=["FE2O3"],
                 woe={"Fe2O3": ["FE2O3"], "Fe2O3+V+TiO2": ["FE2O3", "V", "TIO2"]}),
    "manganese": dict(names=["MANGANESE", "MANGANESE ORE"], need=IRON_NEED, key=["MNO"], woe={"MnO": ["MNO"]}),
}
MIN_TEST_POS = {"gold": 5, "iron": 8, "manganese": 5}


def prepare(name, job, stream, mn):
    s = stream[(stream[job["need"]] > 0).all(axis=1)]  # same sample set for WoE and RF
    c = make_cells(s, job["need"])
    n_raw, st = merge_sites(mn, job["names"])
    n_sites, n_ok = label_cells(c, st)
    c["bx"], c["by"] = (c.x // BLK).astype(int), (c.y // BLK).astype(int)  # fixed grid (no offset)
    print(f"{name}: samples {len(s)}, cells {len(c)}, raw pts {n_raw}, merged sites {n_sites}, "
          f"within 3 km of a cell {n_ok}, positive cells {int(c.pos.sum())}", flush=True)
    return c


def choose_test_blocks(tables, share=0.20, max_tries=5000):
    """Pick ONE fixed set of 50 km blocks as the final test region. Uses only block layout and
    positive-cell counts (never model scores). First random draw that gives ~20% of cells and
    enough positives for every commodity is kept."""
    blocks = sorted({(bx, by) for c in tables.values() for bx, by in zip(c.bx, c.by)})
    big = max(tables.values(), key=len)
    for seed in range(max_tries):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(blocks))
        chosen, cells = set(), 0
        cnt = big.groupby(["bx", "by"]).size().to_dict()
        for i in order:
            b = blocks[i]
            chosen.add(b)
            cells += cnt.get(b, 0)
            if cells >= share * len(big):
                break
        ok = True
        for name, c in tables.items():
            m = np.array([(bx, by) in chosen for bx, by in zip(c.bx, c.by)])
            if not (0.15 <= m.mean() <= 0.27 and c.pos.values[m].sum() >= MIN_TEST_POS[name]):
                ok = False
                break
        if ok:
            return chosen, seed
    sys.exit("could not find a test-block set meeting the positive-count rule")


def boot_ci(score, y, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    thr_all = 0.8  # `score` is already a rank-percentile; same rule as the point estimate
    cap, auc = [], []
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(reps):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        cap.append((score[idx][y[idx] == 1] >= thr_all).mean())
        auc.append(roc_auc_score(y[idx], score[idx]))
    return np.percentile(cap, [2.5, 97.5]), np.percentile(auc, [2.5, 97.5])


def final_test(c, dev, te, kind, spec, trees):
    """Fit on ALL dev cells, score the held-out test blocks once."""
    y = c.pos.values[te]
    if kind == "woe":
        sc = np.zeros(len(te))
        for e in spec:
            sc += woe_table(c, e, dev)["W+"].values[c[e + "_k"].values[te]]
    else:
        X = c[spec].values
        yd = c.pos.values[dev]
        sc = np.zeros(len(te))
        for sd in range(5):
            rng = np.random.default_rng(500 + sd)
            pos, neg = dev[yd == 1], dev[yd == 0]
            idx = np.concatenate([pos, rng.choice(neg, min(8000, len(neg)), replace=False)])
            m = RandomForestClassifier(trees, min_samples_leaf=5, max_features="sqrt", max_depth=8,
                                       class_weight="balanced_subsample", n_jobs=-1, random_state=sd)
            m.fit(X[idx], c.pos.values[idx])
            sc += pd.Series(m.predict_proba(X[te])[:, 1]).rank(pct=True).values
    sc = pd.Series(sc).rank(pct=True).values
    hit = int(((sc >= 0.8) & (y == 1)).sum())
    ci_c, ci_a = boot_ci(sc, y)
    return hit, int(y.sum()), hit / y.sum(), roc_auc_score(y, sc), ci_c, ci_a


def run_job(name, job, c, test_mask, layouts, trees, out):
    t0 = time.time()
    dev = np.where(~test_mask)[0]
    te = np.where(test_mask)[0]
    cd = c.iloc[dev].reset_index(drop=True)            # dev cells for CV
    print(f"\n===== {name}: dev cells {len(dev)} (pos {int(c.pos.values[dev].sum())}), "
          f"TEST cells {len(te)} (pos {int(c.pos.values[te].sum())})", flush=True)
    woe_layers = sorted({e for ls in job["woe"].values() for e in ls})
    classify(c, woe_layers, ref=c.iloc[dev])
    classify(cd, woe_layers)
    tabs = []
    for e in woe_layers:
        tb = woe_table(c, e, dev)
        tb.insert(0, "layer", e)
        tabs.append(tb)
        print(tb.round(2).to_string(index=False), flush=True)
    pd.concat(tabs).to_csv(Path(out) / f"woe_classes_{name}_devonly.csv", index=False)
    models = [("WoE " + lab, "woe", ls) for lab, ls in job["woe"].items()]
    models += [("RF key elements", "rf", job["key"]), ("RF all geochem", "rf", job["need"])]
    rows, imp_all = [], None
    for lab, kind, spec in models:
        if kind == "woe":
            r = np.array([cv_woe(cd, spec, sd) for sd in range(layouts)])
        else:
            res, impsum = [], 0
            for sd in range(layouts):
                rr, imp = cv_rf(cd, spec, sd, trees)
                res.append(rr)
                impsum = impsum + imp
            r = np.array(res)
            if lab == "RF all geochem":
                imp_all = (impsum / layouts).sort_values(ascending=False)
        hit, npos, cap, auc, ci_c, ci_a = final_test(c, dev, te, kind, spec, trees)
        rows.append((name, lab, r[:, 0].mean(), r[:, 1].mean(), hit, npos, cap, auc, ci_c[0], ci_c[1], ci_a[0], ci_a[1]))
        print(f"  done {lab} ({time.time()-t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows, columns=["commodity", "model", "devCV_capture20", "devCV_AUC", "test_hits_top20",
                                      "test_pos", "test_capture20", "test_AUC", "cap_lo95", "cap_hi95", "auc_lo95", "auc_hi95"])
    print(res.round(2).to_string(index=False), flush=True)
    print("RF (all geochem) dev-CV importances:", ", ".join(f"{k} {v:.2f}" for k, v in imp_all.head(6).items()), flush=True)
    return res


def find(root, pattern):
    hits = sorted(Path(root).rglob(pattern))
    if not hits:
        sys.exit(f"Could not find {pattern} under {root}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--only", choices=list(JOBS))
    ap.add_argument("--layouts", type=int, default=10)
    ap.add_argument("--trees", type=int, default=200)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stream = load_stream(find(a.input_dir, "*Stream_Sediments*.kmz"))
    mn = load_minerals(find(a.input_dir, "*Minerals_Kar*.kml"))
    print(f"loaded {len(stream)} stream samples (deduped, in bbox), {len(mn)} occurrence points ({time.time()-t0:.0f}s)", flush=True)
    tables = {n: prepare(n, j, stream, mn) for n, j in JOBS.items()}  # always all, so test blocks are shared
    chosen, seed = choose_test_blocks(tables)
    print(f"\nFinal test region: {len(chosen)} blocks of {BLK:.0f} km (draw seed {seed}), fixed for every model/commodity", flush=True)
    pd.DataFrame(sorted(chosen), columns=["bx", "by"]).to_csv(Path(a.out_dir) / "test_blocks.csv", index=False)
    out = []
    for name, job in JOBS.items():
        if a.only and name != a.only:
            continue
        c = tables[name]
        mask = np.array([(bx, by) in chosen for bx, by in zip(c.bx, c.by)])
        out.append(run_job(name, job, c, mask, a.layouts, a.trees, a.out_dir))
    pd.concat(out).to_csv(Path(a.out_dir) / "woe_vs_rf_summary.csv", index=False)
    print("\nsaved woe_vs_rf_summary.csv, woe_classes_*_devonly.csv, test_blocks.csv to", a.out_dir)


if __name__ == "__main__":
    main()