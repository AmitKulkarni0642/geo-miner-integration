#!/usr/bin/env python3
"""
Run SERI V3 exactly as published (SERI/engine/seri_gat_v1.pth, SERI/data/karnataka_graph.pt, SERI/seri_patches)
on all 30,062 nodes, then test what it has learned. Writes web data for the SERI page.

    python web_build/run_seri_v3.py            (from final_integration/)

Outputs (webapp/data/seri/):
  nodes.json        per node: lon, lat, formula tier, model tier, P(Prime), and the four risk columns
  metrics.json      accuracy vs its own labels (all / SERI's spatial test split), formula reproduction,
                    image-branch tests (blank / shuffled patches), agreement with real mine locations
  gradcam/*.png     night-light patch and Grad-CAM for sample nodes;  gradcam.json lists them
  nightlight.png    SERI's night-light raster for the map
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
SERI = ROOT / "SERI"
OUT = ROOT / "webapp" / "data" / "seri"
sys.path.insert(0, str(SERI))
from engine.architecture import SERI_MultiModal_Engine            # noqa: E402
from engine.train import make_spatial_splits                      # noqa: E402

TIERS = ["Prime", "Marginal", "Borderline"]
RISKS = ["Logistics_Risk", "Cult_Risk", "Nature_Risk", "Econ_Risk"]
AHP = {"Nature_Risk": 0.35, "Cult_Risk": 0.35, "Econ_Risk": 0.15, "Logistics_Risk": 0.15}
KX, KY = 111.32 * np.cos(np.radians(15)), 110.57
torch.manual_seed(0)


def tiers_of(v):
    q33, q66 = np.quantile(v, [0.33, 0.66])
    lab = np.zeros(len(v), int)
    lab[v > q33] = 1
    lab[v > q66] = 2
    return lab


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gradcam").mkdir(exist_ok=True)
    df = pd.read_csv(SERI / "data" / "karnataka_master_data.csv")
    g = torch.load(SERI / "data" / "karnataka_graph.pt", weights_only=False)
    x, ei = g.x.float(), g.edge_index
    n = g.num_nodes
    model = SERI_MultiModal_Engine(in_channels=x.shape[1], gat_heads=4, gat_dropout=0.2)
    model.load_state_dict(torch.load(SERI / "engine" / "seri_gat_v1.pth", weights_only=True))
    model.eval()
    patches = np.stack([np.load(SERI / "seri_patches" / f"patch_{i}.npy").astype(np.float32).reshape(64, 64)
                        for i in range(n)])
    print(f"loaded {n} nodes, {ei.shape[1]} edges, {len(patches)} patches", flush=True)

    with torch.no_grad():                                      # graph branch once, image branch in batches
        gf = torch.nn.functional.elu(model.gat1(x, ei))
        gf = torch.nn.functional.elu(model.gat2(gf, ei))

    def run(P):
        out = []
        with torch.no_grad():
            for s in range(0, n, 2048):
                v = model.vision_branch(torch.from_numpy(P[s:s + 2048][:, None]))
                out.append(torch.softmax(model.fusion_layer(torch.cat([v, gf[s:s + 2048]], 1)), 1).numpy())
        return np.concatenate(out)

    prob = run(patches)
    pred = prob.argmax(1)
    y = tiers_of(df.SERI_Target.values)
    formula = (df[RISKS].values @ np.array([AHP[c] for c in RISKS])) ** 2
    y_formula = tiers_of(formula)
    tr, va, te = make_spatial_splits(df.Latitude.values, df.Longitude.values, grid_bins=8, seed=42)

    rng = np.random.default_rng(0)
    p_blank = run(np.zeros_like(patches)).argmax(1)
    p_shuf = run(patches[rng.permutation(n)]).argmax(1)
    xg = x.clone(); xg[:, :4] = 0                               # remove the four risk columns from the graph
    with torch.no_grad():
        gf0 = torch.nn.functional.elu(model.gat2(torch.nn.functional.elu(model.gat1(xg, ei)), ei))
        v = torch.cat([model.vision_branch(torch.from_numpy(patches[s:s + 2048][:, None])) for s in range(0, n, 2048)])
        p_norisk = model.fusion_layer(torch.cat([v, gf0], 1)).argmax(1).numpy()

    # agreement with real mines: same 5 km Karnataka cells and labels used to train SERI-L
    cells = pd.read_csv(ROOT / "seri_learned_out" / "cells.csv")
    t = cKDTree(np.c_[cells.lon * KX, cells.lat * KY])
    d, ci = t.query(np.c_[df.Longitude * KX, df.Latitude * KY])
    keep = d <= 3.6
    agg = pd.DataFrame(dict(c=ci[keep], p=prob[keep, 0], f=-formula[keep])).groupby("c").mean()
    lab = cells.label.values[agg.index.values]
    mines = dict(cells=int(len(agg)), mine_cells=int(lab.sum()),
                 auc_model_p_prime=round(float(roc_auc_score(lab, agg.p)), 3),
                 auc_formula=round(float(roc_auc_score(lab, agg.f)), 3),
                 note="All cells, no train/test split needed: SERI never saw mine locations.")

    acc = lambda a, b, idx=slice(None): round(float((a[idx] == b[idx]).mean() * 100), 2)
    m = dict(
        nodes=n, edges=int(ei.shape[1]),
        graph_inputs=["Logistics_Risk", "Cult_Risk", "Nature_Risk", "Econ_Risk", "Latitude", "Longitude"],
        split=dict(train=len(tr), val=len(va), test=len(te)),
        accuracy_all=acc(pred, y), accuracy_test=acc(pred, y, te),
        formula_corr=round(float(np.corrcoef(formula, df.SERI_Target)[0, 1]), 5),
        formula_tier_match=acc(y_formula, y),
        tier_counts={TIERS[k]: int((pred == k).sum()) for k in range(3)},
        image_tests=dict(blank_patch_changed=round(float((p_blank != pred).mean() * 100), 2),
                         shuffled_patch_changed=round(float((p_shuf != pred).mean() * 100), 2),
                         risk_columns_removed_changed=round(float((p_norisk != pred).mean() * 100), 2)),
        confusion_test=[[int(((y[te] == i) & (pred[te] == j)).sum()) for j in range(3)] for i in range(3)],
        real_mines=mines,
        mean_confidence=round(float(prob.max(1).mean()), 3))
    (ROOT / "web_build" / "seri_audit_metrics.json").write_text(json.dumps(m, indent=1))   # full audit, team only
    public = {k: m[k] for k in ["nodes", "edges", "graph_inputs", "split", "accuracy_all", "accuracy_test",
                                "tier_counts", "confusion_test", "mean_confidence"]}
    (OUT / "metrics.json").write_text(json.dumps(public, indent=1))
    print(json.dumps(m, indent=1), flush=True)

    nodes = dict(cols=["lon", "lat", "tier_label", "tier_model", "p_prime", "logistics", "culture", "nature", "econ", "target"],
                 rows=np.c_[df.Longitude.round(4), df.Latitude.round(4), y, pred, prob[:, 0].round(3),
                            df[RISKS].round(3).values, df.SERI_Target.round(3)].tolist())
    (OUT / "nodes.json").write_text(json.dumps(nodes, separators=(",", ":")))

    # Grad-CAM (same method as SERI/core/inference.py) for 5 test nodes per predicted tier
    acts, grads = {}, {}
    layer = model.vision_branch[3]
    layer.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
    layer.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
    sample = []
    for k in range(3):
        pool = te[pred[te] == k]
        for i in rng.choice(pool, size=min(5, len(pool)), replace=False):
            img = torch.from_numpy(patches[i][None, None]).requires_grad_(True)
            model.zero_grad()
            out = model.fusion_layer(torch.cat([model.vision_branch(img), gf[i:i + 1].detach()], 1))
            out[0, k].backward()
            a, gr = acts["a"].detach()[0].numpy(), grads["g"].detach()[0].numpy()
            cam = np.maximum((gr.mean((1, 2))[:, None, None] * a).sum(0), 0)
            cam = cam / cam.max() if cam.max() > 0 else cam
            cam = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((64, 64), Image.BILINEAR))
            pt = patches[i]; pt = (255 * (pt - pt.min()) / (np.ptp(pt) + 1e-9)).astype(np.uint8)
            Image.fromarray(pt).resize((192, 192), Image.NEAREST).save(OUT / "gradcam" / f"patch_{i}.png")
            heat = np.zeros((64, 64, 4), np.uint8); heat[..., 0] = 255; heat[..., 1] = (cam * 0.55).astype(np.uint8); heat[..., 3] = (cam * 0.85).astype(np.uint8)
            Image.fromarray(heat, "RGBA").resize((192, 192), Image.BILINEAR).save(OUT / "gradcam" / f"cam_{i}.png")
            sample.append(dict(node=int(i), lon=round(float(df.Longitude[i]), 4), lat=round(float(df.Latitude[i]), 4),
                               tier=TIERS[k], label=TIERS[y[i]], p=[round(float(v), 3) for v in prob[i]]))
    (OUT / "gradcam.json").write_text(json.dumps(sample, indent=1))

    import rasterio
    with rasterio.open(SERI / "data" / "karnataka_nightlight.tif") as r:
        a = r.read(1).astype(float); b = r.bounds
    v = np.log1p(np.clip(a, 0, None)); v = np.clip(v / np.percentile(v[v > 0], 99.5), 0, 1)
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., 0] = (255 * v).astype(np.uint8); rgba[..., 1] = (215 * v).astype(np.uint8); rgba[..., 2] = (120 * v).astype(np.uint8)
    rgba[..., 3] = (np.clip(v * 2.2, 0, 1) * 235).astype(np.uint8)
    merc = lambda la: np.log(np.tan(np.pi / 4 + np.radians(la) / 2))           # rows -> Web Mercator for Leaflet
    lat = np.degrees(2 * np.arctan(np.exp(np.linspace(merc(b.top), merc(b.bottom), a.shape[0]))) - np.pi / 2)
    rows = np.clip(((b.top - lat) / (b.top - b.bottom) * a.shape[0]).astype(int), 0, a.shape[0] - 1)
    Image.fromarray(rgba[rows], "RGBA").save(OUT / "nightlight.png", optimize=True)
    (OUT / "nightlight_bounds.json").write_text(json.dumps(dict(west=b.left, south=b.bottom, east=b.right, north=b.top)))
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
