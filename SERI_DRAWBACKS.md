# SERI V3: drawbacks found, with evidence and fixes

Checked on 2026-12-05 by running SERI's own code and data unchanged
(repository `anuraggsharmaaaa/SERI`, commit 2a6e0ac9 of 24 Nov 2026, checkpoint `engine/seri_gat_v1.pth`,
all 30,062 points). Script: `web_build/run_seri_v3.py`. Raw numbers: `web_build/seri_audit_metrics.json`.

This file is for the team only. These points were removed from the public website.

---

## What V3 improved

- **Real night-light data:** a night-lights raster for Karnataka (500 m) and one real 64×64 patch per point, replacing
  the random images of earlier versions.
- **Spatial test split:** train, validation and test points are separated by map blocks (20,912 / 4,168 / 4,982 points).
- **Real confidence:** confidence is now the model's softmax probability; earlier versions used a random value.
- **Real Grad-CAM:** computed from real gradients.

---

## Drawbacks

### 1. The model learns a formula, not feasibility (critical)
- **Evidence:** the three tiers are the thirds of `SERI_Target`, and
  `SERI_Target ≈ (0.15·Logistics + 0.35·Culture + 0.35·Nature + 0.15·Economics)²`. The correlation is 0.99926, and the
  formula reproduces 100% of the tiers. Those same four columns, plus latitude and longitude, are the graph network's
  inputs, so the model only has to relearn the formula.
- **Fix:** train on labels from the real world: where mines and quarries operate, lease or clearance records, or
  expert ratings. Never derive the label from the inputs.

### 2. The 83% accuracy is not evidence that it works (critical)
- **Evidence:** 83.1% on its held-out blocks (81.1% on all points) only measures how well it copies its own formula.
  Against 7,479 cells of 5 km (260 containing a real mine or quarry), it scores **AUC 0.581**, where 0.5 is guessing.
  The plain formula scores 0.572.
- **Fix:** report performance against independent outcomes (real mine locations) on regions held out from training,
  next to simple baselines.

### 3. The night-light image branch barely matters (high)
- **Evidence:** counting how many of the 30,062 tiers change when one input is altered:

| Change | Tiers that change |
|---|---|
| Every patch replaced by a blank image | 6.7% |
| Patches shuffled between points | 5.2% |
| The four risk inputs set to zero | 66.9% |

  The Grad-CAM maps therefore explain a part of the model that has little effect.
- **Fix:** keep the image branch only if it improves held-out results on real labels. Night lights are more useful as
  a measured feature (brightness for built-up land or economic activity) or for detecting urban areas.

### 4. Nature risk is backwards (high)
- **Evidence:** Bandipur National Park gets Nature_Risk 0.32, lower than the Sandur mining belt (0.42), and more
  forest gives lower risk. The column has only 10 distinct values across 30,062 points.
- **Fix:** compute nature risk from real layers: forest cover (ESA WorldCover or OpenStreetMap) and protected-area
  boundaries and distance to them.

### 5. People risk ignores where people live (high)
- **Evidence:** Cult_Risk has almost no relation to settlement density. Bengaluru scores 0.01, the lowest in the state.
- **Fix:** measure settlement density and distance to towns from OpenStreetMap, the GHSL built-up map or night-light
  brightness.

### 6. No legal limits (high)
- **Evidence:** a point inside a national park can be classed Prime. Nothing in the model blocks protected areas or
  towns.
- **Fix:** apply legal rules as hard stops outside the model: protected areas and buffers, eco-sensitive zones,
  built-up areas.

### 7. The Engine 1 score is dropped (medium)
- **Evidence:** the dashboard sends five sliders (four risks plus the Engine 1 mineral score). The model has six node
  features (four risks, latitude, longitude). `core/inference.py` writes only the first four values into the graph and
  discards the Engine 1 score, so it never affects the result.
- **Fix:** add the Engine 1 score as a real input during training, or combine the engines outside the model with an
  explicit rule.

### 8. The live tab feeds the wrong image (medium)
- **Evidence:** `dashboard/app.py` → `get_terrain_patch()` picks `files[node_idx % len(files)]` from `os.listdir`, so
  the patch follows folder-listing order, not the node number. Node 42 receives `patch_10034.npy`. If the folder is
  missing, it generates a fake terrain image from random noise, and the terrain dropdown only affects that fake image.
- **Fix:** load `seri_patches/patch_<node>.npy` for the selected node, and remove the simulated-terrain option.

### 9. The validation charts are generated, not measured (medium)
- **Evidence:** in `dashboard/app.py`, the loss curves are `0.85·exp(−epoch/9) + 0.12` plus random noise (seed 42),
  and the "factor shock" values are `random.uniform(−0.4, 0.4)`. Neither comes from the model.
- **Fix:** save the real training history from `engine/train.py` and plot it; compute sensitivity by perturbing
  inputs and re-running the model.

### 10. Map points are shifted (low)
- **Evidence:** `get_synchronized_data()` adds `np.random.uniform(−0.015, 0.015)` to every latitude and longitude:
  up to about 1.6 km.
- **Fix:** remove the jitter so points sit at their true coordinates.

### 11. The economics column is undocumented (low)
- **Evidence:** Econ_Risk is the strongest input to our learned model (permutation importance 0.101), but its source
  is not explained anywhere in the repository.
- **Fix:** document its source, or replace it with measured factors (distance to markets, ports and steel plants;
  night-light brightness).

---

## SERI V3 confusion matrix on its own held-out blocks (4,982 points)

| Label \ predicted | Prime | Marginal | Borderline | Correct |
|---|---|---|---|---|
| Prime | 1,912 | 177 | 11 | 91% |
| Marginal | 320 | 1,074 | 157 | 69% |
| Borderline | 36 | 140 | 1,155 | 87% |

---

## How the integration handles these

| SERI problem | What the integration does instead |
|---|---|
| Labels are a formula of the inputs | SERI-L: a graph network trained on 285 Karnataka cells (5 km) containing a real mine or quarry; AUC 0.71 on unseen regions |
| Nature and people risk contradict maps | Factors measured from real map data: forest share, protected-area overlap and distance, road, rail and town distance, settlement density |
| No legal limits | Hard stops within 1 km of a protected area or in built-up land; eco-sensitive flag within 10 km |
| Tier gives no reason | Every decision has a reason; low-feasibility zones name their main limiting factor |
| Engine 1 score never reaches the model | Engines combined by a fixed, explainable rule, so geology always counts |
| Kept from SERI | The economics column (strongest SERI-L input, origin undocumented) and the night-light raster (planned for the built-up rule) |
