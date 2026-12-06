# Geo-Miner integration: how it works

Geo-Miner answers one question for any point in Karnataka:

> **Is there likely to be gold, iron or manganese here, and could it actually be mined?**

Two engines answer the two halves, and the integration combines them into one decision with a reason.

| Part | Question it answers | Where it lives |
|---|---|---|
| **Engine 1: U-Net + lithology** | Is the geology promising for this mineral? | `engine1_local/`, outputs in `geominer_output/engine1/` |
| **SERI-L** (learned feasibility) | Could a mine operate here? | `integration/seri_learned.py`, outputs in `seri_learned_out/` |
| **Legal hard stops** | Is mining here ruled out by law or by a town? | `integration/app.py` |
| **Decision rule** | What is the verdict, and why? | `integration/app.py` (Python), `webapp/js/decide.js` (browser) |

SERI V3 (the original feasibility engine, in `SERI/`) is run and shown on its own, but it is **not** used for decisions.
Section 7 explains why.

---

## 1. Data flow

```
 Stream-sediment geochemistry ─┐
 Lithology 1:50K (11 groups) ──┼─► U-Net (2 km cells) ─► percentile per mineral ─► top 5% ─► 184 candidate zones
 Known occurrences (192 pts) ──┘                                                              │
                                                                                               ▼
 OpenStreetMap: roads, rail, towns, forest, protected areas ─┐                          DECISION RULE
 SERI's economics column ────────────────────────────────────┼─► SERI-L graph network ─► feasibility percentile
 Real mine and quarry locations (training labels) ───────────┘   (5 km cells)            + limiting factor
                                                                                               │
 Protected-area distance, city and town centres ─────────────► hard stops ─────────────────────┤
                                                                                               ▼
                                              decision + reason per zone and per clicked point
```

---

## 2. Engine 1: U-Net + lithology

- **Grid:** Karnataka in 2 km cells: 16,421 cells for gold, 36,369 for iron and manganese.
- **Inputs:**
  - Geochemistry: gold uses Au and As; iron uses Fe₂O₃; manganese uses MnO and Fe₂O₃.
  - A "data present" channel.
  - 11 rock groups from GSI's 1:50K lithology map.
  - No coordinates.
- **Labels:** known occurrence points from `Minerals_Kar`: gold 57, iron 83, manganese 52. After merging these become
  32 / 53 / 30 positive cells. Cells with no known site are treated as unlabelled, not barren.
- **Model:**
  - A 3-level U-Net with about 67,000 parameters.
  - Loss: weighted cross-entropy plus Dice.
  - 150 training steps on 64 km crops, 3 random seeds averaged.
- **Output:** `scores_<mineral>.csv` gives a percentile for every cell (100 = highest in the state).
- **Zones:** the top 5% of cells are flagged. Score peaks at least 10 km apart become candidate zones with a 5 km
  radius, listed in `candidates_<mineral>.csv`. Each zone is labelled by its distance to a known site of that mineral:
  - KNOWN: within 5 km
  - BROWNFIELD: within 15 km
  - GREENFIELD: further away
- **Result:** 184 zones (gold 35, iron 75, manganese 74).
- **Accuracy:** tested on 20 regions of 50 km that the model never trained on (`unet_results/`).

| Mineral | Test AUC (95% range) | Cross-validation AUC | Known sites caught in top 5% |
|---|---|---|---|
| Gold | 0.91 (0.80–0.98) | 0.80 | 4 of 7 |
| Iron | 0.92 (0.83–0.97) | 0.77 | 15 of 23 |
| Manganese | 0.92 (0.81–0.99) | 0.76 | 9 of 11 |

The confusion matrix (`unet_results/confusion_matrix_unet_litho.csv`) only measures accuracy. It is **not** an input
to the integration.

---

## 3. What gets passed on: the "false positives"

A zone that the U-Net scores in the top 5% but that has **no known deposit of that mineral within 5 km** is an
unverified target. These are the "false positives" in the confusion-matrix sense: some may be real deposits and some
may be model errors. These zones, 119 of the 184, are the ones the feasibility check decides on. The 65 zones next to
a known deposit are reported as KNOWN DEPOSIT and not sent on.

---

## 4. SERI-L: the learned feasibility model

SERI-L replaces SERI's own network. Its training answers come from the real world rather than from a formula of its
own inputs.

- **Cells:** 7,652 cells of 5 km whose centres lie inside the Karnataka boundary.
- **Label:** 1 if the cell contains a mapped mine or quarry (OpenStreetMap, 532 sites in Karnataka), otherwise 0.
  285 cells (3.7%) are positive.
- **Eight inputs per cell**, each log-transformed and standardised:
  - forest share
  - protected-area overlap
  - distance to a protected area
  - distance to a road
  - distance to a railway
  - distance to a town
  - settlement density
  - SERI's economics column (`Econ_Risk`)
- **Model:** a 2-layer graph convolutional network (GCN). Each cell is linked to its 8 neighbours.
  - Hidden size 32, dropout 0.3, Adam optimiser (learning rate 0.01, weight decay 5e-4).
  - 300 epochs, 3 seeds averaged.
  - Mine cells are weighted about 26× in the loss, because they are rare.
- **Test:** Karnataka is cut into 50 km regions dealt into 5 folds. Training cells within 5 km of the test region are
  dropped, and all settings were fixed before testing.

| Model, scored on unseen regions | AUC |
|---|---|
| SERI hand weights on real map data | 0.40 |
| Roads only | 0.54 |
| SERI original formula | 0.58 |
| **GCN (SERI-L)** | **0.71** |
| Logistic regression / random forest | 0.73 / 0.73 |
| GCN trained on shuffled labels | 0.53 |

The GCN is about as good as simpler models: the improvement comes from training on real labels, not from the graph.
The shuffled-label test shows it is learning a real signal.

- **Limiting factor:** for each cell, every input is set in turn to the state average, and we record how much the
  feasibility score would rise. The input with the biggest rise is the cell's main limiting factor
  (`integration/seri_learned_explain.py`).

---

## 5. Legal hard stops

These are applied outside the model, because the law is not something to learn from data.

| Rule | Effect | How it is measured |
|---|---|---|
| In or within 1 km of a protected area | **Hard stop** | Distance raster from OpenStreetMap protected areas (0.25 km pixels) |
| Built-up area | **Hard stop** | Within 10 km of a city centre or 2 km of a town centre (OpenStreetMap places) |
| Within 10 km of a protected area | Flag only (default eco-sensitive zone) | Same raster |

The built-up rule is an approximation (circles around centres). Replacing it with satellite built-up data
(night lights or GHSL) is the planned next improvement.

---

## 6. The decision rule

For a zone or a clicked point and a mineral (or "any", which uses the mineral with the highest percentile):

| Step | Check | If yes |
|---|---|---|
| 0 | No U-Net cell within 1.5 km | **NO GEOCHEMISTRY DATA** (unknown, not "no minerals") |
| 1 | U-Net percentile below 95 | **NOT PROSPECTIVE** |
| 2 | Known site of that mineral within 5 km | **KNOWN DEPOSIT** (already discovered) |
| 3 | Within 1 km of a protected area, or built-up | **PROSPECTIVE ZONE**, with a hard-stop reason |
| 4 | No SERI-L cell within 3.75 km (outside the state) | **NO FEASIBILITY DATA** |
| 5 | SERI-L feasibility in the top third (≥ 66.7th percentile) | **MINABLE TARGET** |
| 6 | Otherwise | **PROSPECTIVE ZONE**, with its main limiting factor |

**Why these thresholds:**
- 95%: the cut Engine 1 already uses to form zones.
- 5 km: the zone radius and Engine 1's KNOWN rule.
- 66.7%: the top third, mirroring SERI's "Prime" tier.
- 1 km and 10 km: protected-area buffer and default eco-sensitive zone.

All were fixed before looking at results. They have not yet been tuned or stress-tested; a sensitivity test is planned.

**Current result (184 zones):** 65 known deposits, 30 minable targets, 79 prospective zones and 10 with no
feasibility data. Of the 119 new zones, 15 hit a hard stop (9 protected area, 6 built-up).

| Mineral | Zones | Known | Minable | Prospective | No feasibility data |
|---|---|---|---|---|---|
| Gold | 35 | 20 | 5 | 9 | 1 |
| Iron | 75 | 27 | 8 | 36 | 4 |
| Manganese | 74 | 18 | 17 | 34 | 5 |

---

## 7. Why SERI V3 is not used for decisions

SERI V3 was run unchanged on all 30,062 of its points (`web_build/run_seri_v3.py`):

- **It learns a formula.** Its three tiers are the thirds of `SERI_Target`, and
  `SERI_Target = (0.15·Logistics + 0.35·Culture + 0.35·Nature + 0.15·Economics)²`. That formula has correlation
  0.99926 with `SERI_Target` and reproduces 100% of the tiers. Those four columns are also the model's inputs.
- **Its 83.1% test accuracy** only measures how well it copies that formula. Against real mine locations it scores
  AUC 0.58, the same as the formula alone (0.57).
- **The night-light images barely matter.** A blank image changes 6.7% of its tiers; removing the risk columns
  changes 66.9%.
- **Some of its data contradicts maps.** Nature risk is lower in Bandipur National Park (0.32) than in the Sandur
  mining belt (0.42), and the column has only 10 distinct values. People risk gives Bengaluru 0.01, the lowest in
  the state.
- **The Engine 1 score is dropped.** The dashboard sends it, but inference keeps only the four risk values.
- **Parts of the dashboard are simulated.** The live tab loads the wrong patch (node 42 gets `patch_10034.npy`), the
  loss curves and "factor shocks" are random numbers, and map points are shifted by up to 1.6 km.

**Kept from SERI:** the economics column, which is SERI-L's strongest input (origin undocumented), and the night-light
raster, planned as the input for the built-up rule. The full list with fixes is in `SERI_DRAWBACKS.md`
(kept off the public website).

---

## 8. The website (`webapp/`, deployable to Vercel)

**Live:** https://geo-miner-sandy.vercel.app

| Page | What it shows |
|---|---|
| `index.html` | The problem, the two engines, key numbers |
| `seri.html` | SERI V3 run on its own: click any of 30,062 points for its tier, probability and risk inputs; night-light layer; results; Grad-CAM |
| `unet.html` | U-Net run on its own: potential map per mineral, held-out accuracy, confusion matrix, figures, candidate zones |
| `integration.html` | The full system: click anywhere for the live decision, zone table, why the feasibility model is trusted, limits |

**Why the models don't run on Vercel:** PyTorch is about 700 MB, and Vercel functions are capped at 250 MB. So the
neural networks run offline (`web_build/`) and save their outputs as data files. The **decision rule runs live in the
browser** (`webapp/js/decide.js`), and it gives the same answer as the Python backend on all 3,716 test points
(`web_build/check_decide.mjs`, 0 mismatches).

---

## 9. How to run and rebuild

From `final_integration/`:

```powershell
# Local dashboard (FastAPI backend + UI) -> http://127.0.0.1:8001/ui
..\.venv\Scripts\uvicorn.exe integration.app:app --port 8001

# Rebuild the website data
..\.venv\Scripts\python.exe web_build\run_seri_v3.py          # SERI V3 on all points (needs torch_geometric)
..\.venv\Scripts\python.exe web_build\export_integration.py   # integration, U-Net, SERI-L data
node web_build\check_decide.mjs                               # browser rule == Python backend

# Preview the website locally -> http://127.0.0.1:8090
cd webapp; ..\..\.venv\Scripts\python.exe -m http.server 8090

# Deploy (needs a Vercel account): from webapp/
npx vercel        # preview
npx vercel --prod # production
```

Rebuilding the models themselves (U-Net, SERI-L, held-out test) is covered in `README.md`.

---

## 10. Known limits

- Each engine is tested separately; the combined decisions have not been checked against new discoveries.
- Most SERI-L training sites are stone quarries, so the model learns where mining happens in general.
- SERI-L learns where mining already happens, not what is legally allowed; that is why the hard stops are separate.
- OpenStreetMap misses some quarries and under-counts forest.
- The built-up rule uses circles around city and town centres.
- SERI's economics column is used but its origin is undocumented.
- Gold has only 7 test sites, so its accuracy range is wide.
- On the website, factor values (forest, road, rail, town) are shown for the 5 km cell, not the exact point. The
  decision itself uses exactly the same inputs as the backend.

---

## 11. File map

| Path | Contents |
|---|---|
| `SERI/` | SERI V3 repository (unchanged) |
| `geo_miner_codespace/` | Engine 1 repository (unchanged) |
| `engine1_local/` | Engine 1 scripts taken from the teammate's notebook |
| `integration/app.py` | Backend: loads both engines, hard stops, decision rule, API, map layers |
| `integration/seri_learned.py`, `seri_learned_explain.py` | SERI-L training, testing, limiting factors |
| `integration/seri_v2_fetch.py`, `mine_labels.py`, `seri_compute.py` | OpenStreetMap download, mine labels, map-based factors |
| `integration/engine1_shortlist_local.py` | Runs Engine 1 and writes scores and candidates |
| `web_build/` | Offline build for the website and the browser-rule check |
| `webapp/` | The website (static, Vercel-ready) |
| `unet_results/`, `seri_learned_out/`, `geominer_output/` | Model outputs |
| `docs/` | Integration PDF and diagrams |
