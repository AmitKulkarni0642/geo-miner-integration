"""Stage 2: candidate-zone extraction from a cell score map.
  1. flag the top Q% of cells by score (rank-based, so it works for uncalibrated U-Net or WoE scores)
  2. ZONES  = 8-connected groups of flagged cells
  3. PEAKS  = greedy non-maximum suppression over flagged cells, highest score first, min spacing SPACING_KM
  4. CANDIDATE area = all cells whose centre is within RADIUS_KM of the peak
Settings fixed in advance: Q = 5 %, SPACING_KM = 10, RADIUS_KM = 5 (U-Net trained on 7x7-cell blobs -> peaks are
only accurate to several km, so a candidate is a ~10 km-wide area, not a point)."""
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

Q, SPACING_KM, RADIUS_KM, CELL = 5.0, 10.0, 5.0, 2.0


def zones_and_peaks(cx, cy, score, q=Q, spacing=SPACING_KM):
    n = len(score)
    r = pd.Series(score).rank(pct=True, method="first").values
    flag = r > 1 - q / 100
    # connected components on the cell grid
    ix, iy = cx - cx.min(), cy - cy.min()
    grid = np.zeros((ix.max() + 1, iy.max() + 1), bool)
    grid[ix[flag], iy[flag]] = True
    lab, nz = ndimage.label(grid, structure=np.ones((3, 3)))
    zone = np.where(flag, lab[ix, iy], 0)
    # greedy NMS
    xy = np.c_[cx + 0.5, cy + 0.5] * CELL
    order = np.where(flag)[0][np.argsort(-score[flag], kind="stable")]
    peaks = []
    for i in order:
        if all(np.hypot(*(xy[i] - xy[j])) > spacing for j in peaks):
            peaks.append(i)
    return np.array(peaks, int), zone, nz, flag


def candidate_members(cx, cy, peaks, radius=RADIUS_KM):
    xy = np.c_[cx + 0.5, cy + 0.5] * CELL
    tree = cKDTree(xy)
    return [np.array(tree.query_ball_point(xy[p], radius + 1e-6), int) for p in peaks]


def capture_curve(members, pos, kmax):
    """For K = 1..kmax: union area (cells), sites (positive cells) inside the union, candidates holding >=1 site."""
    covered = np.zeros(len(pos), bool)
    rows = []
    hits = 0
    for k, m in enumerate(members[:kmax], 1):
        hits += int(pos[m].any())
        covered[m] = True
        rows.append(dict(K=k, cells=int(covered.sum()), sites=int(pos[covered].sum()), cand_with_site=hits))
    return pd.DataFrame(rows)


def random_baseline(cx, cy, pos, kmax, reps=500, seed=0, spacing=SPACING_KM, radius=RADIUS_KM):
    """Random peaks (same spacing rule, same radius) placed on the same cells: sites captured for K = 1..kmax."""
    rng = np.random.default_rng(seed)
    xy = np.c_[cx + 0.5, cy + 0.5] * CELL
    tree = cKDTree(xy)
    out = np.zeros((reps, kmax)); cand = np.zeros((reps, kmax))
    for r in range(reps):
        covered = np.zeros(len(pos), bool); peaks = []; hits = 0
        for i in rng.permutation(len(pos)):
            if len(peaks) == kmax:
                break
            if all(np.hypot(*(xy[i] - xy[j])) > spacing for j in peaks):
                peaks.append(i)
                m = tree.query_ball_point(xy[i], radius + 1e-6)
                hits += int(pos[m].any()); covered[m] = True
                out[r, len(peaks) - 1] = pos[covered].sum(); cand[r, len(peaks) - 1] = hits
    return out, cand
