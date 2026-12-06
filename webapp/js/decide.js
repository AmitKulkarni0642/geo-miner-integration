// Geo-Miner integration rule, run in the browser. Mirrors GET /point in integration/app.py exactly
// (checked against the Python backend by web_build/check_decide.mjs).
// Works in the browser (fetch) and in Node (pass a loader).

const MINERALS = ["gold", "iron", "manganese"];

function b64bytes(s) {
  if (typeof atob === "function") {
    const bin = atob(s); const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(s, "base64"));
}

export async function loadIntegration(get) {
  const [rule, e1, cells, prot, urban, known, zones] = await Promise.all(
    ["rule", "engine1_grid", "cells", "protected", "urban_points", "known_points", "zones"].map(n => get(`integration/${n}.json`)));
  const grid = {};
  for (const m of MINERALS) {
    const g = e1[m], b = b64bytes(g.data);
    grid[m] = { ...g, v: new Uint16Array(b.buffer, b.byteOffset, b.byteLength / 2) };
  }
  // SERI-L cells: index the 5 km grid for nearest-cell lookup
  const C = cells.cols.reduce((o, c, i) => (o[c] = i, o), {});
  const xs = cells.rows.map(r => r[C.x]), ys = cells.rows.map(r => r[C.y]);
  const cx0 = Math.min(...xs), cy0 = Math.min(...ys), cmap = new Map();
  cells.rows.forEach((r, i) => cmap.set(`${Math.round((r[C.x] - cx0) / rule.l_cell)},${Math.round((r[C.y] - cy0) / rule.l_cell)}`, i));
  // protected-area class raster from run-length encoding
  const vals = b64bytes(prot.values), lb = b64bytes(prot.lengths);
  const lens = new Uint32Array(lb.buffer, lb.byteOffset, lb.byteLength / 4);
  const pc = new Uint8Array(prot.nx * prot.ny);
  for (let i = 0, p = 0; i < vals.length; i++) { pc.fill(vals[i], p, p + lens[i]); p += lens[i]; }
  return { rule, grid, cells, C, cx0, cy0, cmap, prot: { ...prot, cls: pc }, urban, known, zones };
}

function engine1At(D, m, x, y) {
  const g = D.grid[m], r = D.rule, cxF = Math.floor(x / r.e1_cell), cyF = Math.floor(y / r.e1_cell);
  let best = null, bd = Infinity;
  for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
    const cx = cxF + dx, cy = cyF + dy, i = cx - g.x0, j = cy - g.y0;
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) continue;
    const v = g.v[j * g.nx + i]; if (v === 65535) continue;
    const d = Math.hypot((cx + 0.5) * r.e1_cell - x, (cy + 0.5) * r.e1_cell - y);
    if (d < bd) { bd = d; best = v / 10; }
  }
  return bd <= r.e1_cell * 0.75 ? best : null;
}

function nearestCell(D, x, y) {
  const r = D.rule, ix = Math.round((x - D.cx0) / r.l_cell), iy = Math.round((y - D.cy0) / r.l_cell);
  let bi = -1, bd = Infinity;
  for (let dx = -2; dx <= 2; dx++) for (let dy = -2; dy <= 2; dy++) {
    const i = D.cmap.get(`${ix + dx},${iy + dy}`); if (i === undefined) continue;
    const row = D.cells.rows[i], d = Math.hypot(row[D.C.x] - x, row[D.C.y] - y);
    if (d < bd) { bd = d; bi = i; }
  }
  if (bi < 0) {                       // far outside the state: same global nearest cell as the backend's KD-tree
    D.cells.rows.forEach((row, i) => { const d = Math.hypot(row[D.C.x] - x, row[D.C.y] - y); if (d < bd) { bd = d; bi = i; } });
  }
  return [bi, bd];
}

function minDist(pts, x, y) { let b = Infinity; for (const p of pts) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < b) b = d; } return b; }

export function feasibility(D, lon, lat) {
  const r = D.rule, x = lon * r.kx, y = lat * r.ky;
  const [i, d] = nearestCell(D, x, y);
  const inside = d <= r.l_cell * 0.75;
  const row = i >= 0 ? D.cells.rows[i] : null, C = D.C;
  const P = D.prot;
  const pr = Math.min(Math.max(Math.floor((y - P.y0) / P.res), 0), P.ny - 1);
  const pcol = Math.min(Math.max(Math.floor((x - P.x0) / P.res), 0), P.nx - 1);
  const pclass = P.cls[pr * P.nx + pcol];
  const prot = pclass === 2;
  const built = minDist(D.urban.city, x, y) <= r.city_km || minDist(D.urban.town, x, y) <= r.town_km;
  const veto = prot || built;
  const pct = inside && row ? row[C.feasibility_pct] : null;
  const ok = inside && !veto && pct >= r.feas_pct;
  const lim = row ? D.cells.factors[row[C.limiting]] : null;
  let reason;
  if (prot) reason = "Hard stop: in or within 1 km of a protected area (Wildlife Protection Act)";
  else if (built) reason = "Hard stop: built-up area (city or town)";
  else if (!inside) reason = "Outside Karnataka: no feasibility model here";
  else if (ok) reason = "In the top third of Karnataka for feasibility";
  else reason = `Feasibility in the lower two-thirds; main limiting factor: ${lim}`;
  return {
    feasibility_pct: pct === null ? null : Math.round(pct * 10) / 10, feasible: ok, hard_stop: veto,
    hard_stop_type: prot ? "protected area" : (built ? "built-up area" : null),
    eco_sensitive_zone: pclass >= 1 && !veto, limiting_factor: ok || veto ? null : lim, reason,
    protected_band: ["more than 10 km", "1 to 10 km", "within 1 km"][pclass],
    factors: row && inside ? {
      forest_cover_pct: row[C.forest_cover_pct], protected_overlap_pct: row[C.protected_overlap_pct],
      road_km: row[C.road_km], rail_km: row[C.rail_km], town_km: row[C.nearest_town_km],
      settlements: row[C.settlement_pressure], seri_economics: row[C.econ_v1], mine_in_cell: row[C.label] === 1
    } : null
  };
}

export function decide(D, lat, lon, mineral = "any") {
  const r = D.rule, x = lon * r.kx, y = lat * r.ky;
  const geo = {};
  for (const m of MINERALS) geo[m] = engine1At(D, m, x, y);
  const pick = (mineral === "any" ? MINERALS : [mineral]).filter(m => geo[m] !== null);
  const best = pick.length ? pick.reduce((a, b) => (geo[b] > geo[a] ? b : a)) : null;
  const feas = feasibility(D, lon, lat);
  let nearest = null;
  if (best) {
    for (const z of D.zones) if (z.mineral === best) {
      const d = Math.hypot((z.lon - lon) * r.kx, (z.lat - lat) * r.ky);
      if (!nearest || d < nearest.km) nearest = { rank: z.rank, category: z.category, decision: z.decision, km: Math.round(d * 10) / 10 };
    }
  }
  const prospective = best !== null && geo[best] >= r.geo_pct;
  let decision, why;
  const kd = best ? minDist(D.known[best], x, y) : Infinity;
  if (best === null) { decision = "NO GEOCHEMISTRY DATA"; why = "No stream-sediment samples here, so Engine 1 cannot judge (unknown, not 'no minerals')"; }
  else if (!prospective) { decision = "NOT PROSPECTIVE"; why = `Best mineral (${best}) is at the ${geo[best].toFixed(1)} percentile; Engine 1 needs the top 5%`; }
  else if (kd <= r.known_km) { decision = "KNOWN DEPOSIT"; why = `A known ${best} occurrence lies ${kd.toFixed(1)} km away: already discovered`; }
  else if (feas.feasible) { decision = "MINABLE TARGET"; why = `Top 5% ${best} potential and top-third feasibility, no legal hard stop`; }
  else if (feas.feasibility_pct === null && !feas.hard_stop) { decision = "NO FEASIBILITY DATA"; why = feas.reason; }
  else { decision = "PROSPECTIVE ZONE"; why = `Top 5% ${best} potential, but not minable now. ${feas.reason}`; }
  return { lat, lon, engine1: { best_mineral: best, percentiles: geo, prospective, nearest_zone: nearest, known_km: isFinite(kd) ? Math.round(kd * 10) / 10 : null },
           feasibility: feas, decision, reason: why };
}
