# Geo-Miner integrated backend (Engine 1 + SERI)

## What it does

Engine 1 asks whether the geology looks like a deposit. SERI asks whether the place could be mined.

```
stream geochemistry + lithology + lineaments
        -> Engine 1: U-Net + lithology score per 2 km cell (3 seeds)
        -> top 5% cells -> peaks >= 10 km apart -> 5 km candidate zones
        -> KNOWN (<= 5 km from a known deposit)        -> KNOWN DEPOSIT
           BROWNFIELD / GREENFIELD ("false positives") -> SERI gate
                median SERI_Target of SERI points within 5 km
                <= 0.064 (SERI's own "Prime" tier, lowest third) -> MINABLE TARGET
                >  0.064                                         -> PROSPECTIVE ZONE (+ main risk driver)
                no SERI points                                   -> NO SERI DATA
```

## Files

| File | Role |
|---|---|
| `run_pipeline.py` | **One command** that runs everything (steps 1 to 3 below) and writes `geominer_output/` |
| `engine1_shortlist_local.py` | Step 1: Engine 1. Mirrors the teammate's `final_shortlist.py` and imports her modules unchanged from `../engine1_local/` |
| `seri_gate.py` | Step 2: the integration logic (SERI feasibility gate and decision) |
| `integration_map.py` | Step 3: maps |
| `api.py` | Backend API serving the results |
| `kaggle_integration_cell.py` | The same gate packaged for Kaggle (optional) |

## Run

From the project folder:

```
.venv\Scripts\python integration\run_pipeline.py          # about 2 minutes on CPU
.venv\Scripts\uvicorn integration.api:app --port 8000     # then open http://127.0.0.1:8000/docs
```

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | Which run is loaded, the model, the threshold |
| `GET /summary` | Per-mineral counts for each decision |
| `GET /zones?mineral=iron&decision=MINABLE TARGET` | Zone list: U-Net percentile, SERI risk, risk driver, rock groups |
| `GET /zones/{mineral}/{rank}` | One zone in full |
| `GET /point?lat=15.17&lon=76.59&mineral=iron` | Any location: Engine 1 score, SERI risk and the decision |
| `GET /maps/{mineral}` | Map PNG |
| `POST /reload` | Reload outputs after a new pipeline run |

## Known limits

- The minable cut-off (0.064) is a choice: SERI's lowest third. Change it with `--minable-quantile`.
- SERI's grid starts at 74.5°E, so the west coast comes back as NO SERI DATA.
- SERI's Nature_Risk is suspect: Kodagu forest scores 0.105, the lowest value. The script that built the layer
  (`SERI.py`) is not in the repo.
- SERI's GCN, confidence and dashboard metrics are not used. Only its risk layers and its weighted score are used.

## v3: integrated dashboard (Engine 1 + SERI-L)

```
.venv\Scripts\python integration\seri_v2_fetch.py --only mines    # real mine/quarry sites (OpenStreetMap)
.venv\Scripts\python integration\mine_labels.py                    # -> seri_v2_data/mine_sites.csv
.venv\Scripts\python integration\seri_learned.py                   # train + out-of-region test (about 6 min)
.venv\Scripts\python integration\seri_learned_explain.py           # main limiting factor per cell
.venv\Scripts\uvicorn integration.app:app --port 8001              # open http://127.0.0.1:8001/
```

| File | Role |
|---|---|
| `seri_learned.py` | SERI-L: GCN trained on 285 real mine cells; compared with hand weights, LR, RF, MLP on 50 km block CV |
| `seri_learned_explain.py` | For each cell, the factor that holds feasibility back most |
| `app.py` | Backend for the dashboard: `/point`, `/zones`, `/summary`, `/trust`, `/layers/{potential,feasibility,verdict}.png` |
| `static/index.html` | Dashboard (Leaflet bundled locally; only the basemap needs internet) |

Rule: Engine 1 top 5% -> known occurrence of that mineral within 5 km = KNOWN DEPOSIT; hard stop (in or within 1 km of
a protected area, or a built-up area) = never minable; SERI-L top third of Karnataka = MINABLE TARGET; else PROSPECTIVE ZONE.
