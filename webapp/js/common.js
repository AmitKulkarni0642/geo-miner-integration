// Shared helpers for all pages.
export const getJSON = p => fetch(`data/${p}`).then(r => { if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); });
export const getText = p => fetch(`data/${p}`).then(r => r.text());
export const $ = (s, el = document) => el.querySelector(s);
export const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
export const pct = (v, d = 0) => (v === null || v === undefined) ? "–" : `${(v * 100).toFixed(d)}%`;
export const MINERAL_NAME = { gold: "Gold", iron: "Iron", manganese: "Manganese", any: "Best of all three" };

export const DECISION = {
  "MINABLE TARGET": { c: "var(--good)", icon: "✓", short: "Minable target" },
  "PROSPECTIVE ZONE": { c: "var(--warn)", icon: "!", short: "Prospective zone" },
  "KNOWN DEPOSIT": { c: "var(--known)", icon: "●", short: "Known deposit" },
  "NOT PROSPECTIVE": { c: "#5d636c", icon: "–", short: "Not prospective" },
  "NO GEOCHEMISTRY DATA": { c: "var(--nodata)", icon: "?", short: "No geochemistry data" },
  "NO FEASIBILITY DATA": { c: "var(--nodata)", icon: "?", short: "No feasibility data" },
};
export function pill(decision, extra = "") {
  const d = DECISION[decision] || { c: "#888", icon: "", short: decision };
  return `<span class="pill" title="${decision}"><i style="background:${d.c}"></i>${d.icon} ${d.short}${extra}</span>`;
}

export function nav(active) {
  const links = [["index.html", "Overview"], ["seri.html", "SERI"], ["unet.html", "U-Net"], ["integration.html", "Integration"]];
  const el = document.createElement("nav");
  el.className = "top";
  el.innerHTML = `<div class="wrap"><a class="brand" href="index.html">Geo<span>·</span>Miner</a>${links.map(([h, t]) =>
    `<a class="l${h === active ? " on" : ""}" href="${h}">${t}</a>`).join("")}</div>`;
  document.body.prepend(el);
  const f = document.createElement("footer");
  f.innerHTML = `<div class="wrap">Geo-Miner · Karnataka mineral prospectivity capstone. Models run offline (see <code>web_build/</code>);
  the integration rule runs live in your browser and matches the Python backend on all 3,716 test points.</div>`;
  document.body.append(f);
}

// hover tooltip
const tip = Object.assign(document.createElement("div"), { className: "tip" });
document.addEventListener("DOMContentLoaded", () => document.body.append(tip));
export function hover(el, html) {
  el.addEventListener("mousemove", e => { tip.innerHTML = typeof html === "function" ? html() : html; tip.style.display = "block";
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 270) + "px"; tip.style.top = (e.clientY + 14) + "px"; });
  el.addEventListener("mouseleave", () => { tip.style.display = "none"; });
}

// horizontal bars: rows = [{label, value, color?, note?}], max = scale end; ref = optional reference line value
export function bars(el, rows, { max = 1, digits = 2, ref = null, refLabel = "" } = {}) {
  el.innerHTML = `<div class="bars">${rows.map(r => `<div class="bar" data-tip="${(r.note || "").replace(/"/g, "&quot;")}">
    <span>${r.label}</span><div class="t">${ref !== null ? `<div style="position:absolute;left:${ref / max * 100}%;top:-4px;bottom:-4px;border-left:1px dashed #8a8f98"></div>` : ""}
    <div class="f" style="width:${Math.max(0, r.value) / max * 100}%;background:${r.color || "var(--teal)"}"></div></div>
    <span class="val">${Number(r.value).toFixed(digits)}</span></div>`).join("")}</div>
    ${ref !== null ? `<div class="small muted">Dashed line: ${refLabel}</div>` : ""}`;
  el.querySelectorAll(".bar").forEach((b, i) => hover(b, `<b>${rows[i].label}</b>: ${Number(rows[i].value).toFixed(digits)}${rows[i].note ? `<br>${rows[i].note}` : ""}`));
}

// Leaflet base map
export function baseMap(id, opts = {}) {
  const map = L.map(id, { zoomControl: false, preferCanvas: true, minZoom: 6, maxZoom: 13, ...opts }).setView([15.0, 76.2], 7);
  L.control.zoom({ position: "topright" }).addTo(map);
  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    { attribution: "Basemap © Esri", maxZoom: 16 }).addTo(map);
  return map;
}
export function refLabels(map) {
  return L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 16, pane: "shadowPane" }).addTo(map);
}
export async function outline(map) {
  const o = await getJSON("integration/outline.json");
  L.geoJSON(o, { style: { color: "#c9ccd1", weight: 1.2, fill: false, opacity: .7 }, interactive: false }).addTo(map);
}
