// Proves the browser rule (webapp/js/decide.js) gives the same answers as the Python backend (integration/app.py).
//   node web_build/check_decide.mjs        (from final_integration/, after export_integration.py)
import { readFileSync } from "node:fs";
import { loadIntegration, decide } from "../webapp/js/decide.js";

const get = async p => JSON.parse(readFileSync(new URL(`../webapp/data/${p}`, import.meta.url)));
const D = await loadIntegration(get);
const exp = JSON.parse(readFileSync(new URL("./check_points.json", import.meta.url)));
let bad = 0;
const fields = ["decision", "best", "feas", "hard", "esz", "limiting"];
const counts = {};
for (const e of exp) {
  const r = decide(D, e.lat, e.lon, e.mineral);
  const got = { decision: r.decision, best: r.engine1.best_mineral, feas: r.feasibility.feasibility_pct,
                hard: r.feasibility.hard_stop_type, esz: r.feasibility.eco_sensitive_zone, limiting: r.feasibility.limiting_factor };
  counts[e.decision] = (counts[e.decision] || 0) + 1;
  const diff = fields.filter(f => JSON.stringify(got[f] ?? null) !== JSON.stringify(e[f] ?? null));
  for (const m of ["gold", "iron", "manganese"]) if (JSON.stringify(r.engine1.percentiles[m]) !== JSON.stringify(e.geo[m])) diff.push("geo_" + m);
  if (diff.length) { bad++; if (bad <= 10) console.log("MISMATCH", e.lat.toFixed(4), e.lon.toFixed(4), e.mineral, diff.map(f => `${f}: py=${JSON.stringify(e[f] ?? e.geo?.[f.slice(4)])} js=${JSON.stringify(got[f] ?? r.engine1.percentiles[f.slice(4)])}`).join(" | ")); }
}
console.log(`checked ${exp.length} point/mineral cases, mismatches: ${bad}`);
console.log("decisions covered:", counts);
process.exit(bad ? 1 : 0);
