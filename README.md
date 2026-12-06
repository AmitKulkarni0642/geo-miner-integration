# Geo-Miner: final integration

Engine 1 (U-Net + lithology, geology) and SERI (feasibility), combined into one decision per zone.
Everything needed to run the integration is in this folder.

**Live web app:** https://geo-miner-sandy.vercel.app

## Folder layout

| Folder | What it is |
|---|---|
| `SERI/` | Clone of github.com/anuraggsharmaaaa/SERI (SERI V3, commit 2a6e0ac9, 2026-11-24) |
| `geo_miner_codespace/` | Clone of github.com/aparajitha2005/geo_miner_codespace (commit 352a84e, 2026-11-21) |
| `engine1_local/` | Engine 1 scripts taken from `geominer_full_pipeline_kaggle.ipynb`, run locally unchanged |
| `integration/` | Integration code: dashboard backend (`app.py`), frontend (`static/`), SERI-L model, pipeline scripts |
| `u-net-with-woe-dataset/` | Input data: stream sediments, Minerals_Kar, lithology 1:50K, lineaments |
| `seri_v2_data/` | OpenStreetMap layers (roads, rail, places, forest, protected areas, mines) |
| `geominer_output/engine1/` | Engine 1 outputs read by the dashboard: `scores_*.csv`, `candidates_*.csv` |
| `seri_learned_out/` | SERI-L (learned feasibility GCN) outputs and weights |
| `unet_results/` | U-Net held-out test results, confusion matrices, ROC and map figures |
| `docs/` | Integration PDF and architecture diagrams |

## Run the dashboard

From this folder:

```powershell
..\.venv\Scripts\uvicorn.exe integration.app:app --port 8001
```

Then open http://127.0.0.1:8001/ui (ready in about 10 s).

## Rebuild the pieces

```powershell
# Engine 1 (U-Net + lithology) -> geominer_output/engine1
..\.venv\Scripts\python.exe integration\engine1_shortlist_local.py --data-dir u-net-with-woe-dataset --litho-dir "u-net-with-woe-dataset\Lithology 50 K" --out-dir geominer_output\engine1

# SERI-L feasibility model -> seri_learned_out
..\.venv\Scripts\python.exe integration\seri_learned.py
..\.venv\Scripts\python.exe integration\seri_learned_explain.py --dir seri_learned_out

# U-Net held-out test (about 15 min) -> unet_results
..\.venv\Scripts\python.exe engine1_local\geominer_litho_compare.py --input-dir u-net-with-woe-dataset --litho-dir "u-net-with-woe-dataset\Lithology 50 K" --out-dir unet_results
```

Note: `integration/run_pipeline.py` still calls the older SERI gate (`seri_gate.py`), not SERI-L.

## Decision rule (integration/app.py)

1. Engine 1 percentile >= 95 for that mineral, else NOT PROSPECTIVE
2. Known site of that mineral within 5 km -> KNOWN DEPOSIT
3. Within 1 km of a protected area, or built-up -> PROSPECTIVE ZONE (hard stop)
4. Outside the feasibility cells -> NO FEASIBILITY DATA
5. SERI-L feasibility in the top third -> MINABLE TARGET, else PROSPECTIVE ZONE (with limiting factor)

Current result: 184 zones = 65 known, 30 minable, 79 prospective, 10 no feasibility data.

## Status of SERI V3 (checked 2026-12-05)

- New and usable: `data/karnataka_nightlight.tif` (500 m, EPSG:4326, covers Karnataka) and real 64x64 patches.
- Training uses a spatial block split and real softmax confidence.
- Labels are still the three tiers of `SERI_Target`, which the weighted formula of the CSV's own risk columns
  reproduces 100%. `karnataka_master_data.csv` is unchanged from the earlier version.
- The live-inference dashboard tab loads the wrong node's patch (picked by folder-listing position; node 42 gets
  patch_10034.npy) and generates simulated terrain if the folder is missing; loss curves and factor-shock values in
  the validation tab are generated with random numbers. The Engine 1 slider is dropped before the model.
- The integration therefore keeps using SERI-L for feasibility; the night-light raster is the planned next input.

## Website (Vercel)

`webapp/` is a static site with four pages: Overview, SERI (run on its own), U-Net (run on its own) and Integration
(live decision for any point). SERI's drawbacks are kept off the site, in `SERI_DRAWBACKS.md`. The models run offline in `web_build/`; the decision rule runs
in the browser and matches the Python backend on all 3,716 test points. Full explanation: `INTEGRATION_README.md`.

```powershell
cd webapp; ..\..\.venv\Scripts\python.exe -m http.server 8090   # preview at http://127.0.0.1:8090
npx vercel --prod                                                # deploy (needs a Vercel login)
```
