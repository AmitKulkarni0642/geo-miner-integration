#!/usr/bin/env python3
"""
LIVE DEMO 1  -  Weights of Evidence (WoE) baseline, Geo-Miner (Karnataka)

    python demo_woe.py --input-dir <folder with the Stream_Sediments KMZ and Minerals_Kar KML>
Options:
    --only gold|iron|manganese     one commodity (about 20 s each)
    --layouts 3                    number of random spatial-CV layouts (default 3)
    --out-dir .                    where the map PNGs and CSV go

What it shows, step by step
  1  load + clean the stream-sediment data, load the known occurrences
  2  build 2 km cells, label cells that contain known sites, fix ONE test region (20 blocks of 50 km)
  3  WoE evidence tables per element (how much more often known sites fall in each class)
  4  spatial cross-validation on the development blocks, then ONE scoring of the test blocks
  5  a map: WoE score for every cell, known sites overlaid, test blocks outlined

Needs geominer_woe_rf.py in the same folder.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geominer_woe_rf as g

REF = {"gold": ["AU", "AS_"], "iron": ["FE2O3"], "manganese": ["MNO"]}
NICE = {"AU": "Au", "AS_": "As", "SB": "Sb", "CU": "Cu", "PB": "Pb", "ZN": "Zn",
        "FE2O3": "Fe2O3", "V": "V", "TIO2": "TiO2", "MNO": "MnO"}
KX, KY = 111.32 * np.cos(np.radians(15)), 110.57       # km per degree, same projection as the pipeline


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def woe_eval(c, layers, test):
    """WoE score for every cell (edges and weights from DEV cells only) + one-shot test metrics."""
    dev, te = np.where(~test)[0], np.where(test)[0]
    g.classify(c, layers, ref=c.iloc[dev])
    sc = np.zeros(len(c))
    for e in layers:
        sc += g.woe_table(c, e, dev)["W+"].values[c[e + "_k"].values]
    pct = pd.Series(sc).rank(pct=True).values
    hit, npos, cap, auc, ci_c, ci_a = g.final_test(c, dev, te, "woe", layers, 0)
    return pct, dict(hits=hit, npos=npos, auc=auc, auc_lo=ci_a[0], auc_hi=ci_a[1])


def draw_map(ax, c, pct, chosen, title):
    lon, lat = c.x.values / KX, c.y.values / KY
    sc = ax.scatter(lon, lat, c=pct, s=2.2, cmap="YlOrRd", vmin=0, vmax=1, linewidths=0)
    p = c.pos.values == 1
    ax.scatter(lon[p], lat[p], marker="x", s=26, c="black", linewidths=1.1, label="known site (cell)")
    for bx, by in chosen:
        ax.add_patch(Rectangle((bx * g.BLK / KX, by * g.BLK / KY), g.BLK / KX, g.BLK / KY,
                               fill=False, ec="#1f77b4", lw=0.8))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Longitude (E)")
    ax.set_ylabel("Latitude (N)")
    ax.set_aspect(1 / np.cos(np.radians(15)))
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--only", choices=list(g.JOBS))
    ap.add_argument("--layouts", type=int, default=3)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    banner("STEP 1  Load and clean the data")
    stream = g.load_stream(g.find(a.input_dir, "*Stream_Sediments*.kmz"))
    mn = g.load_minerals(g.find(a.input_dir, "*Minerals_Kar*.kml"))
    print(f"stream-sediment samples after removing duplicates: {len(stream):,}")
    print(f"zeros in Au/As/Sb treated as 'not reported': Au reported {stream.AU.notna().mean():.0%}, "
          f"As {stream.AS_.notna().mean():.0%}, Sb {stream.SB.notna().mean():.0%}")
    print(f"known occurrence points (NGDR): {len(mn)}   ({time.time()-t0:.0f}s)")

    banner("STEP 2  Cells, labels and the fixed test region")
    tables = {n: g.prepare(n, j, stream, mn) for n, j in g.JOBS.items()}
    chosen, seed = g.choose_test_blocks(tables)
    print(f"\ntest region: {len(chosen)} blocks of 50 km, fixed once (draw seed {seed}); "
          f"never used for fitting or choosing anything")

    rows = []
    for name, job in g.JOBS.items():
        if a.only and name != a.only:
            continue
        layers = REF[name]
        c = tables[name]
        test = np.array([(bx, by) in chosen for bx, by in zip(c.bx, c.by)])
        dev = np.where(~test)[0]
        cd = c.iloc[dev].reset_index(drop=True)

        banner(f"{name.upper()}   dev cells {len(dev):,} (positives {int(cd.pos.sum())}) | "
               f"test cells {int(test.sum()):,} (positives {int(c.pos.values[test].sum())})")
        print("STEP 3  WoE evidence per class (W+ > 0 means sites are over-represented)")
        pct, tm = woe_eval(c, layers, test)
        for e in layers:
            t = g.woe_table(c, e, dev)
            t.insert(0, "element", NICE[e])
            print(t.round(2).to_string(index=False), "\n")

        print(f"STEP 4  Spatial cross-validation on dev blocks ({a.layouts} layouts) -> then ONE test scoring")
        g.classify(cd, layers)
        cv = np.array([g.cv_woe(cd, layers, s) for s in range(a.layouts)])
        print(f"  dev CV : {cv[:,0].mean():.2f} of held-out sites in the top 20% of cells (chance 0.20), "
              f"AUC {cv[:,1].mean():.2f} (chance 0.50)")
        print(f"  TEST   : {tm['hits']} of {tm['npos']} test sites in the top 20%, "
              f"AUC {tm['auc']:.2f} (95% interval {tm['auc_lo']:.2f}-{tm['auc_hi']:.2f})")
        rows.append(dict(commodity=name, model="WoE " + "+".join(NICE[e] for e in layers),
                         devCV_capture20=cv[:, 0].mean(), devCV_AUC=cv[:, 1].mean(),
                         test_hits=tm["hits"], test_pos=tm["npos"], test_AUC=tm["auc"]))

        fig, ax = plt.subplots(figsize=(6.2, 7.2))
        sc = draw_map(ax, c, pct, chosen,
                      f"{name.capitalize()}: WoE score ({'+'.join(NICE[e] for e in layers)})\n"
                      f"x = known site, blue squares = test blocks; blank = no data")
        fig.colorbar(sc, ax=ax, shrink=0.7, label="score percentile")
        fig.tight_layout()
        f = Path(a.out_dir) / f"map_woe_{name}.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        print(f"\nSTEP 5  map saved: {f}   ({time.time()-t0:.0f}s)")

    banner("SUMMARY")
    s = pd.DataFrame(rows)
    print(s.round(2).to_string(index=False))
    s.to_csv(Path(a.out_dir) / "demo_woe_summary.csv", index=False)
    print(f"\ntotal time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()