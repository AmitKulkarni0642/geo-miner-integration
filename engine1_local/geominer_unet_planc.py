#!/usr/bin/env python3
"""
Geo-Miner Plan C: small U-Net trained on KNOWN OCCURRENCES (not on the pathfinder score).

Run (Kaggle or local), next to geominer_woe_rf.py:
    python geominer_unet_planc.py --input-dir /kaggle/input/<dataset> --out-dir /kaggle/working
Options: --only gold|iron|manganese  --layouts 2  --seeds 3  --steps 300  --base 12

DESIGN (all choices fixed before looking at results)
  Grid      : 2 km cells (same cell table as the WoE / RF / logistic models). NO IDW filling.
              Cells with no measurement are zero-filled AND flagged by a "data present" channel.
  Inputs    : standardised key elements (gold: Au, As; iron: Fe2O3; manganese: MnO, Fe2O3)
              + data-present channel. No coordinates. Standardisation uses dev cells only.
  Target    : known-site cells (merged within 2 km, nearest cell within 3 km), dilated by one
              cell (3x3) for TRAINING only. Evaluation uses the undilated site cells.
  Loss      : BCE (pos_weight = n_neg/n_pos, capped at 100) + 0.5 * soft Dice, computed only on
              populated cells in the TRAINING blocks. Everything else (other folds, the fixed test
              blocks, empty cells) carries no loss. "No site" is unlabelled, not confirmed barren.
  Model     : 3-level U-Net (2 down-samplings), GroupNorm, base 12 filters, 1 output logit.
  Training  : fixed number of steps on random 32x32 crops (64 km): half centred near a training
              site, half near a random training cell. No early stopping on held-out data, no
              flips/rotations (structural trends are oriented).
  Evaluation: SAME dev spatial folds as the other models (make_folds, seeds 0..layouts-1) and the
              SAME fixed test blocks (choose_test_blocks). Metric: share of held-out site cells in
              the top 20% of held-out cells ("capture@20", chance 0.20) and AUC. The test blocks are
              scored once, by models trained on all dev cells (average of `seeds` seeds).
Note: held-out and test INPUT values are visible to the network (convolutional context) but never
their labels. Torch code was written without being run in the authoring environment unless the
smoke test below says otherwise.
"""
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geominer_woe_rf as g

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KEYS = {"gold": ["AU", "AS_"], "iron": ["FE2O3"], "manganese": ["MNO", "FE2O3"]}
CROP = 32


# ------------------------------------------------------------------ model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(4, o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(4, o), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    def __init__(self, in_ch, base=12):
        super().__init__()
        self.e1, self.e2, self.b = block(in_ch, base), block(base, base * 2), block(base * 2, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = block(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        xb = self.b(F.max_pool2d(x2, 2))
        y = self.d2(torch.cat([self.u2(xb), x2], 1))
        y = self.d1(torch.cat([self.u1(y), x1], 1))
        return self.out(y)[:, 0]


def dice_loss(logit, tgt, m, eps=1.0):
    p = torch.sigmoid(logit) * m
    t = tgt * m
    return 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)


# ------------------------------------------------------------------ raster from the cell table
class Raster:
    def __init__(self, c, keys, dev_mask):
        self.ix = (c.cx - c.cx.min()).values
        self.iy = (c.cy - c.cy.min()).values
        self.nx, self.ny = int(self.ix.max()) + 1, int(self.iy.max()) + 1
        chans = []
        for e in keys:
            v = c[e].values
            mu, sd = v[dev_mask].mean(), v[dev_mask].std() + 1e-9  # dev cells only, no labels
            r = np.zeros((self.nx, self.ny), np.float32)
            r[self.ix, self.iy] = (v - mu) / sd
            chans.append(r)
        present = np.zeros((self.nx, self.ny), np.float32)
        present[self.ix, self.iy] = 1.0
        chans.append(present)
        self.X = np.stack(chans)                      # (C+1, nx, ny)
        self.pos = np.zeros((self.nx, self.ny), bool)
        self.pos[self.ix, self.iy] = c.pos.values == 1
        self.present = present.astype(bool)

    def with_extra(self, vec):
        """Copy of the raster with one extra input channel (value per cell, 0 where no cell)."""
        r = object.__new__(Raster)
        r.__dict__.update(self.__dict__)
        ch = np.zeros((self.nx, self.ny), np.float32)
        ch[self.ix, self.iy] = vec
        r.X = np.concatenate([self.X, ch[None]], 0)
        return r

    def cell_mask(self, sel):
        m = np.zeros((self.nx, self.ny), bool)
        m[self.ix[sel], self.iy[sel]] = True
        return m


def train_model(R, train_sel, steps, base, seed, dilate=1, poscap=100.0):
    """train_sel: boolean array over cells = cells that carry loss (training blocks only)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_r = R.cell_mask(train_sel)
    tgt_r = (maximum_filter((R.pos & train_r).astype(np.uint8), size=2 * dilate + 1) > 0) & R.present
    n_pos = max(int((tgt_r & train_r).sum()), 1)
    n_neg = int((train_r & ~tgt_r).sum())
    pw = float(min(max(n_neg / n_pos, 1.0), poscap))
    pos_xy = np.argwhere(R.pos & train_r)
    cell_xy = np.argwhere(train_r)
    model = SmallUNet(R.X.shape[0], base).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    X = torch.from_numpy(R.X)
    Tt = torch.from_numpy(tgt_r.astype(np.float32))
    Mt = torch.from_numpy(train_r.astype(np.float32))
    model.train()
    for step in range(steps):
        xs, ts, ms = [], [], []
        for k in range(16):
            src = pos_xy if (k % 2 == 0 and len(pos_xy)) else cell_xy
            cx, cy = src[rng.integers(len(src))]
            x0 = int(np.clip(cx - rng.integers(4, CROP - 4), 0, max(R.nx - CROP, 0)))
            y0 = int(np.clip(cy - rng.integers(4, CROP - 4), 0, max(R.ny - CROP, 0)))
            xs.append(X[:, x0:x0 + CROP, y0:y0 + CROP])
            ts.append(Tt[x0:x0 + CROP, y0:y0 + CROP])
            ms.append(Mt[x0:x0 + CROP, y0:y0 + CROP])
        xb, tb, mb = torch.stack(xs).to(DEVICE), torch.stack(ts).to(DEVICE), torch.stack(ms).to(DEVICE)
        logit = model(xb)
        bce = F.binary_cross_entropy_with_logits(logit, tb, pos_weight=torch.tensor(pw, device=DEVICE), reduction="none")
        loss = (bce * mb).sum() / mb.sum().clamp(min=1) + 0.5 * dice_loss(logit, tb, mb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict(model, R):
    model.eval()
    px, py = (-R.nx) % 4, (-R.ny) % 4
    x = F.pad(torch.from_numpy(R.X)[None], (0, py, 0, px)).to(DEVICE)
    out = model(x)[0, :R.nx, :R.ny].cpu().numpy()
    return out[R.ix, R.iy]                      # logit per cell, aligned with the cell table


# ------------------------------------------------------------------ evaluation
def fused(R, c, keys, train_sel, oof=True):
    """Mid-fusion: add a logistic-regression score channel. Fitted on TRAINING cells only.
    oof=True: training cells get OUT-OF-FOLD scores (inner 50 km block folds), so the network does
    not see an in-sample, over-optimistic score on the cells it learns from."""
    X = c[keys].values
    mu, sd = X[train_sel].mean(0), X[train_sel].std(0) + 1e-9
    Z = (X - mu) / sd
    y = c.pos.values

    def fit(idx):
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Z[idx], y[idx])

    tr = np.where(train_sel)[0]
    s = fit(tr).decision_function(Z)
    if oof:
        sub = c.iloc[tr].reset_index(drop=True)
        fi = g.make_folds(sub, 999)
        for k in range(g.K):
            te_k, tr_k = tr[fi == k], tr[fi != k]
            if y[tr_k].sum() >= 3:
                s[te_k] = fit(tr_k).decision_function(Z[te_k])
    s = (s - s[train_sel].mean()) / (s[train_sel].std() + 1e-9)
    return R.with_extra(s)


def run(name, c, keys, chosen, a):
    t0 = time.time()
    test = np.array([(bx, by) in chosen for bx, by in zip(c.bx, c.by)])
    dev_idx = np.where(~test)[0]
    cd = c.iloc[dev_idx].reset_index(drop=True)
    R = Raster(c, keys, ~test)
    print(f"\n===== {name}: cells {len(c)}, dev positives {int(cd.pos.sum())}, test positives "
          f"{int(c.pos.values[test].sum())}, grid {R.nx}x{R.ny}, channels {keys + ['present']}, device {DEVICE}", flush=True)
    cv = []
    for layout in range(a.layouts):
        f = g.make_folds(cd, layout)
        pct = np.full(len(c), np.nan)
        for j in range(g.K):
            held = dev_idx[f == j]
            if c.pos.values[held].sum() == 0:
                continue
            train_sel = np.zeros(len(c), bool)
            train_sel[dev_idx[f != j]] = True
            lg = np.zeros(len(c))
            Rf = fused(R, c, keys, train_sel, a.oof) if a.fusion else R
            for s in range(a.seeds):
                lg += predict(train_model(Rf, train_sel, a.steps, a.base, 100 * layout + 10 * j + s, a.dilate, a.poscap), Rf)
            pct[held] = pd.Series(lg[held]).rank(pct=True).values
            print(f"  layout {layout} fold {j} done ({time.time()-t0:.0f}s)", flush=True)
        cv.append(g.score_pooled(c, pct))
    cv = np.array(cv)
    if a.skip_test:
        print(f"  dev CV: capture {cv[:,0].mean():.2f} AUC {cv[:,1].mean():.2f}  (test blocks NOT scored)  ({time.time()-t0:.0f}s)", flush=True)
        return dict(commodity=name, model="U-Net (Plan C) " + a.tag, devCV_capture20=cv[:, 0].mean(), devCV_AUC=cv[:, 1].mean())
    # final: train on all dev cells, score the fixed test blocks once
    train_sel = ~test
    Rf = fused(R, c, keys, train_sel, a.oof) if a.fusion else R
    lg = np.zeros(len(c))
    for s in range(a.seeds):
        lg += predict(train_model(Rf, train_sel, a.steps, a.base, 9000 + s, a.dilate, a.poscap), Rf)
    run.last = dict(lg=lg / a.seeds, test=test)   # kept for the demo map script
    te = np.where(test)[0]
    y = c.pos.values[te]
    sc = pd.Series(lg[te]).rank(pct=True).values
    hit = int(((sc >= 0.8) & (y == 1)).sum())
    ci_c, ci_a = g.boot_ci(sc, y)
    auc = roc_auc_score(y, sc)
    print(f"  dev CV: capture {cv[:,0].mean():.2f} AUC {cv[:,1].mean():.2f} | TEST: {hit}/{int(y.sum())} in top 20%, "
          f"AUC {auc:.2f} (95% {ci_a[0]:.2f}-{ci_a[1]:.2f})  ({time.time()-t0:.0f}s)", flush=True)
    return dict(commodity=name, model="U-Net (Plan C) " + a.tag, devCV_capture20=cv[:, 0].mean(), devCV_AUC=cv[:, 1].mean(),
                test_hits_top20=hit, test_pos=int(y.sum()), test_capture20=hit / y.sum(), test_AUC=auc,
                cap_lo95=ci_c[0], cap_hi95=ci_c[1], auc_lo95=ci_a[0], auc_hi95=ci_a[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--only", choices=list(g.JOBS))
    ap.add_argument("--layouts", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--fusion", action="store_true", help="add a logistic-score input channel (fitted on training cells only)")
    ap.add_argument("--oof", action="store_true", help="fusion channel uses out-of-fold scores on training cells")
    ap.add_argument("--dilate", type=int, default=1, help="target dilation in cells (1 = 3x3)")
    ap.add_argument("--poscap", type=float, default=100.0, help="cap on BCE pos_weight")
    ap.add_argument("--skip-test", action="store_true", help="tuning mode: never score the test blocks")
    ap.add_argument("--tag", default="", help="label for this configuration; also used in the output file name")
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    stream = g.load_stream(g.find(a.input_dir, "*Stream_Sediments*.kmz"))
    mn = g.load_minerals(g.find(a.input_dir, "*Minerals_Kar*.kml"))
    tables = {n: g.prepare(n, j, stream, mn) for n, j in g.JOBS.items()}
    chosen, seed = g.choose_test_blocks(tables)
    print(f"test region: {len(chosen)} blocks (draw seed {seed}), same as the other models", flush=True)
    rows = [run(n, tables[n], KEYS[n], chosen, a) for n in g.JOBS if not a.only or n == a.only]
    pd.DataFrame(rows).to_csv(Path(a.out_dir) / f"unet_planc_summary{a.tag.replace(' ', '_')}.csv", index=False)
    print("\nsaved summary csv")


if __name__ == "__main__":
    main()