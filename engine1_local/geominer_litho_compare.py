#!/usr/bin/env python3
"""
Geo-Miner: does a LITHOLOGY layer cut the false positives?  WoE and U-Net, with and without lithology.

    python geominer_litho_compare.py --input-dir <folder with Stream_Sediments KMZ, Minerals_Kar KML
                                      and the "Lithology 50 K" shapefile/zip> --out-dir out
Options: --only gold|iron|manganese  --steps 150 --seeds 3 --dilate 3 --layouts 2 --no-cv
         --litho-dir <folder>   if the lithology files are somewhere else

Four models, everything else identical (same cells, labels, fixed test blocks, dev folds, seeds):
  WoE            geochem evidence only (demo_woe.REF layers)            = current baseline
  WoE + litho    + binary lithology evidence (geominer_litho.WOE_LITHO, fixed per commodity)
  U-Net          geochem channels + data-present                         = current Plan C model
  U-Net + litho  + 11 lithology channels (all groups, same for every commodity, no hand-picking)

Read-outs on the fixed test blocks (scored once): AUC, and for the top 5 / 10 / 20 % of cells:
recall (known sites caught), precision and number of flagged cells with no known site ("false
positives"; NOT confirmed barren). Plus a paired bootstrap of the AUC change caused by lithology.
Dev spatial CV (same folds as the other scripts) is reported next to it.
Needs geominer_woe_rf.py, geominer_unet_planc.py, demo_woe.py, geominer_litho.py in the same folder.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geominer_woe_rf as g
import geominer_unet_planc as u
import demo_woe as d
import geominer_litho as L

MODELS = ["WoE", "WoE + litho", "U-Net", "U-Net + litho"]
TOPS = (5, 10, 20)


# ------------------------------------------------------------------ data
def prepare(input_dir, litho_dir=None, cache="litho_grid.npz"):
    t0 = time.time()
    stream = g.load_stream(g.find(input_dir, "*Stream_Sediments*.kmz"))
    mn = g.load_minerals(g.find(input_dir, "*Minerals_Kar*.kml"))
    tables = {n: g.prepare(n, j, stream, mn) for n, j in g.JOBS.items()}
    chosen, seed = g.choose_test_blocks(tables)
    G = L.LithoGrid(L.find_litho(litho_dir or input_dir), cache=cache)
    for c in tables.values():
        G.add_to_cells(c)
    print(f"test region: {len(chosen)} blocks (draw seed {seed}), same as before; data ready ({time.time()-t0:.0f}s)",
          flush=True)
    return tables, chosen, G


# ------------------------------------------------------------------ WoE (geochem classes + binary lithology)
def woe_setup(c, geo, lit, ref):
    """Geochem classes from `ref` rows (dev cells only); lithology layers are already 0/1."""
    g.classify(c, geo, ref=ref)
    for gname in lit:
        c[f"P_{gname}_k"] = c[f"P_{gname}"].astype(int)
    return geo + [f"P_{gname}" for gname in lit]


def woe_scores(c, layers, fit_idx):
    sc = np.zeros(len(c))
    for e in layers:
        sc += g.woe_table(c, e, fit_idx)["W+"].values[c[e + "_k"].values]
    return sc


def woe_run(c, test, geo, lit, layouts, cv=True):
    dev = np.where(~test)[0]
    layers = woe_setup(c, geo, lit, c.iloc[dev])
    score = woe_scores(c, layers, dev)                       # weights from dev cells only
    cvr = (np.nan, np.nan)
    if cv:
        cd = c.iloc[dev].reset_index(drop=True)
        woe_setup(cd, geo, lit, cd)
        cvr = np.array([g.cv_woe(cd, layers, s) for s in range(layouts)]).mean(0)
    return score, cvr


def litho_woe_table(c, test):
    """Dev-only W+/contrast of every lithology group (presence) - for interpretation only."""
    dev = np.where(~test)[0]
    rows = []
    for gname in L.GROUPS:
        c[f"P_{gname}_k"] = c[f"P_{gname}"].astype(int)
        t = g.woe_table(c, f"P_{gname}", dev).iloc[1]        # class 1 = unit present in the cell
        rows.append(dict(group=gname, name=L.GROUP_NAMES[gname], pos_cells=int(t.pos_cells), cells=int(t.cells),
                         W_plus=t["W+"], contrast=t.contrast, studentised=t["C/s"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ U-Net
def build_raster(c, keys, test, G=None):
    R = u.Raster(c, keys, ~test)
    if G is not None:
        ch = G.unet_channels(int(c.cx.min()), int(c.cy.min()), R.nx, R.ny)
        R.X = np.concatenate([R.X, ch], 0).astype(np.float32)
    return R


def unet_run(c, test, R, a, cv=True, label=""):
    t0 = time.time()
    dev_idx = np.where(~test)[0]
    cvr = (np.nan, np.nan)
    if cv:
        cd = c.iloc[dev_idx].reset_index(drop=True)
        res = []
        for layout in range(a.layouts):
            f = g.make_folds(cd, layout)
            pct = np.full(len(c), np.nan)
            for j in range(g.K):
                held = dev_idx[f == j]
                if c.pos.values[held].sum() == 0:
                    continue
                tr = np.zeros(len(c), bool)
                tr[dev_idx[f != j]] = True
                lg = np.zeros(len(c))
                for s in range(a.seeds):
                    lg += u.predict(u.train_model(R, tr, a.steps, a.base, 100 * layout + 10 * j + s, a.dilate, 100.0), R)
                pct[held] = pd.Series(lg[held]).rank(pct=True).values
            res.append(g.score_pooled(c, pct))
        cvr = np.array(res).mean(0)
        print(f"    {label}: dev CV done ({time.time()-t0:.0f}s)", flush=True)
    lg = np.zeros(len(c))
    for s in range(a.seeds):                                  # final: all dev cells, same seeds for both variants
        lg += u.predict(u.train_model(R, ~test, a.steps, a.base, 9000 + s, a.dilate, 100.0), R)
    print(f"    {label}: final model trained ({time.time()-t0:.0f}s)", flush=True)
    return lg / a.seeds, cvr


# ------------------------------------------------------------------ metrics
def test_metrics(score, c, test):
    te = np.where(test)[0]
    y = c.pos.values[te]
    sc = pd.Series(score[te]).rank(pct=True).values
    out = dict(test_cells=len(te), test_sites=int(y.sum()), test_AUC=roc_auc_score(y, sc))
    _, ci = g.boot_ci(sc, y)
    out["auc_lo95"], out["auc_hi95"] = ci
    # flag EXACTLY k% of test cells for every model; WoE scores have many ties, broken by a fixed random order
    order = np.lexsort((np.random.default_rng(0).random(len(sc)), -sc))
    for k in TOPS:
        flag = np.zeros(len(sc), bool)
        flag[order[:int(round(len(sc) * k / 100))]] = True
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        out[f"recall_top{k}"] = tp / max(y.sum(), 1)
        out[f"precision_top{k}"] = tp / max(flag.sum(), 1)
        out[f"sites_top{k}"] = tp
        out[f"FP_top{k}"] = fp
    return out


def paired_auc_diff(s_new, s_old, c, test, reps=2000, seed=0):
    te = np.where(test)[0]
    y = c.pos.values[te]
    a, b = s_new[te], s_old[te]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(diffs, [2.5, 97.5]), float(np.mean(np.array(diffs) > 0))


# ------------------------------------------------------------------ one commodity
def run_commodity(name, c, chosen, G, a, cv=True):
    t0 = time.time()
    test = np.array([(bx, by) in chosen for bx, by in zip(c.bx, c.by)])
    print(f"\n===== {name}: cells {len(c):,}, dev sites {int(c.pos.values[~test].sum())}, "
          f"test sites {int(c.pos.values[test].sum())}", flush=True)
    geo, lit, keys = d.REF[name], L.WOE_LITHO[name], u.KEYS[name]
    scores, cvs = {}, {}
    scores["WoE"], cvs["WoE"] = woe_run(c, test, geo, [], a.layouts, cv)
    scores["WoE + litho"], cvs["WoE + litho"] = woe_run(c, test, geo, lit, a.layouts, cv)
    print(f"    WoE models done ({time.time()-t0:.0f}s)", flush=True)
    scores["U-Net"], cvs["U-Net"] = unet_run(c, test, build_raster(c, keys, test), a, cv, "U-Net")
    scores["U-Net + litho"], cvs["U-Net + litho"] = unet_run(c, test, build_raster(c, keys, test, G), a, cv, "U-Net + litho")
    rows = []
    for m in MODELS:
        r = dict(commodity=name, model=m, devCV_capture20=cvs[m][0], devCV_AUC=cvs[m][1])
        r.update(test_metrics(scores[m], c, test))
        rows.append(r)
    eff = []
    for fam in ("WoE", "U-Net"):
        dd, ci, p = paired_auc_diff(scores[fam + " + litho"], scores[fam], c, test)
        eff.append(dict(commodity=name, family=fam, test_AUC_change=dd, lo95=ci[0], hi95=ci[1], share_boot_improved=p))
    pct = {m: pd.Series(scores[m]).rank(pct=True).values for m in MODELS}
    print(f"    {name} done ({time.time()-t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(eff), pct, test, litho_woe_table(c, test)


# ------------------------------------------------------------------ figures
def figures(name, c, test, pct, chosen, res, out_dir, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    cols = {"WoE": "#9ecae1", "WoE + litho": "#1f6f8b", "U-Net": "#f5b971", "U-Net + litho": "#d9822b"}
    te = np.where(test)[0]
    y = c.pos.values[te]
    files = []

    fig, ax = plt.subplots(2, 2, figsize=(12, 13), sharex=True, sharey=True)
    for a_, m in zip(ax.ravel(), MODELS):
        r = res[res.model == m].iloc[0]
        sc = d.draw_map(a_, c, pct[m], chosen, f"{m}   test AUC {r.test_AUC:.2f}, "
                        f"top 10%: {r.sites_top10}/{r.test_sites} sites, {r.FP_top10:,} FP")
    fig.colorbar(sc, ax=ax, shrink=0.5, label="score percentile")
    fig.suptitle(f"{name.capitalize()}: x = known site, blue = test blocks, blank = no stream data", fontsize=11)
    files.append(Path(out_dir) / f"map_litho_{name}.png")
    fig.savefig(files[-1], dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in MODELS:
        s = pd.Series(pct[m][te]).rank(pct=True).values
        fpr, tpr, _ = roc_curve(y, s)
        ax[0].plot(fpr, tpr, color=cols[m], lw=2.2 if "litho" in m else 1.4, ls="-" if "litho" in m else "--",
                   label=f"{m}  AUC {roc_auc_score(y, s):.2f}")
    ax[0].plot([0, 1], [0, 1], ":", color="grey")
    ax[0].set(title=f"{name.capitalize()}: ROC on test blocks", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend(loc="lower right", fontsize=9)
    x = np.arange(len(TOPS))
    for i, m in enumerate(MODELS):
        r = res[res.model == m].iloc[0]
        ax[1].bar(x + (i - 1.5) * 0.2, [r[f"recall_top{k}"] for k in TOPS], 0.2, color=cols[m], label=m)
    ax[1].plot(x, [k / 100 for k in TOPS], "k_", ms=30, mew=2, label="chance")
    ax[1].set(xticks=x, xticklabels=[f"top {k}%" for k in TOPS], ylim=(0, 1), ylabel="share of test sites caught",
              title="Recall at a fixed flagged area (same area = same number of flagged cells)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    files.append(Path(out_dir) / f"roc_recall_litho_{name}.png")
    fig.savefig(files[-1], dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--litho-dir", default=None)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--only", choices=list(g.JOBS))
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dilate", type=int, default=3)
    ap.add_argument("--layouts", type=int, default=2)
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--no-cv", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tables, chosen, G = prepare(a.input_dir, a.litho_dir, cache=out / "litho_grid.npz")
    R, E, W = [], [], []
    for name in g.JOBS:
        if a.only and name != a.only:
            continue
        res, eff, pct, test, lw = run_commodity(name, tables[name], chosen, G, a, cv=not a.no_cv)
        figures(name, tables[name], test, pct, chosen, res, out)
        R.append(res), E.append(eff), W.append(lw.assign(commodity=name))
        cols = ["model", "devCV_AUC", "test_AUC", "auc_lo95", "auc_hi95", "sites_top10", "FP_top10",
                "precision_top10", "sites_top20", "FP_top20", "test_sites"]
        print(res[cols].round(3).to_string(index=False), flush=True)
        print(eff.round(3).to_string(index=False), flush=True)
    pd.concat(R).to_csv(out / "litho_compare_summary.csv", index=False)
    pd.concat(E).to_csv(out / "litho_effect_auc.csv", index=False)
    pd.concat(W).to_csv(out / "litho_woe_groups_devonly.csv", index=False)
    print(f"\nsaved litho_compare_summary.csv, litho_effect_auc.csv, litho_woe_groups_devonly.csv, maps -> {out} "
          f"(total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
