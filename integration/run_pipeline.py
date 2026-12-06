#!/usr/bin/env python3
"""
Geo-Miner end-to-end backend pipeline (one command):

  Engine 1 (U-Net + lithology)  ->  candidate zones  ->  SERI feasibility gate  ->  decision + maps

    python integration/run_pipeline.py                      # defaults below, final model with lithology
    python integration/run_pipeline.py --no-litho           # geochemistry-only U-Net (fallback)

Outputs (in --out-dir, default geominer_output/):
  engine1/   candidates_<mineral>.csv, scores_<mineral>.csv     (Engine 1)
  final/     integrated_<mineral>.csv, integration_summary.csv, integration_map_<mineral>.png   (Engine 1 + SERI)
  manifest.json                                                   (settings, counts, timings; read by the API)
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def step(label, cmd):
    print(f"\n=== {label}\n$ {' '.join(map(str, cmd))}", flush=True)
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode:
        sys.exit(f"step failed: {label} (exit {r.returncode})")
    return round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "u-net-with-woe-dataset"))
    ap.add_argument("--litho-dir", default=str(ROOT / "u-net-with-woe-dataset" / "Lithology 50 K"))
    ap.add_argument("--no-litho", action="store_true")
    ap.add_argument("--seri-csv", default=str(ROOT / "SERI" / "data" / "karnataka_master_data.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "geominer_output"))
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--minable-quantile", type=float, default=0.33)
    a = ap.parse_args()
    out = Path(a.out_dir)
    e1, fin = out / "engine1", out / "final"
    py = sys.executable
    t = {}

    cmd = [py, HERE / "engine1_shortlist_local.py", "--data-dir", a.data_dir, "--out-dir", e1]
    if not a.no_litho:
        cmd += ["--litho-dir", a.litho_dir]
    t["engine1_s"] = step("1/3 Engine 1: U-Net prospectivity + candidate zones", cmd)
    t["seri_gate_s"] = step("2/3 SERI feasibility gate", [py, "-I", HERE / "seri_gate.py", "--engine1-dir", e1,
                                                         "--seri-csv", a.seri_csv, "--out-dir", fin,
                                                         "--radius-km", a.radius_km, "--minable-quantile", a.minable_quantile])
    t["maps_s"] = step("3/3 Maps", [py, "-I", HERE / "integration_map.py", "--integrated-dir", fin, "--scores-dir", e1])

    import pandas as pd
    summ = pd.read_csv(fin / "integration_summary.csv").fillna(0)
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        engine1_model="U-Net + litho" if not a.no_litho else "U-Net (geochemistry only)",
        settings=dict(radius_km=a.radius_km, minable_quantile=a.minable_quantile, data_dir=a.data_dir,
                      litho_dir=None if a.no_litho else a.litho_dir, seri_csv=a.seri_csv),
        timings=t,
        summary=summ.to_dict(orient="records"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))
    print("\n" + summ.to_string(index=False))
    print(f"\nall outputs in {out} (manifest.json written)")


if __name__ == "__main__":
    main()
