"use strict";
// Project sections added on top of FlyScope. Every number comes from results-data.js, which is built
// from the stored result tables (scripts/export_results_site.py). The live demo (demo.js, paired.js)
// is unchanged; this file only shows or hides it and adds the section views in the same visual style.
(() => {
const R = results;
const g = id => document.getElementById(id);
const RUNGS = ["rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap"];
const RN = {rung1_full_shuffle: "Rung 1", rung2_sign_shuffle: "Rung 2", rung3_degree_strength_swap: "Rung 3",
  rung4_region_swap: "Rung 4", rung5_spatial_swap: "Rung 5"};
const C = {mint: "#69ebcd", violet: "#b69aff", orange: "#ffb779", native: "#ff6b6b", good: "#5fd39a", warn: "#ffcf6b",
  bad: "#ff7a7a", r3: "#6aa6e6", r4: "#ffa94d", r5: "#5fd39a", grey: "#7f8b97"};
const RC = {rung3_degree_strength_swap: C.r3, rung4_region_swap: C.r4, rung5_spatial_swap: C.r5};
const pct = (x, d = 2) => x == null ? "–" : (100 * x).toFixed(d) + "%";
const num = (x, d = 2) => x == null ? "–" : Number(x).toFixed(d);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const svg = (w, h, body, label = "") => `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${esc(label)}">${body}</svg>`;
const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) * (r1 - r0) / ((d1 - d0) || 1);
const logs = (d0, d1, r0, r1) => v => r0 + (Math.log10(v) - Math.log10(d0)) * (r1 - r0) / (Math.log10(d1) - Math.log10(d0));
const grid = (y, ticks, x0, x1, fmt = v => v) => ticks.map(v => `<path d="M${x0} ${y(v)}H${x1}" stroke="#2a3845" stroke-dasharray="3 4"/><text x="${x0 - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join("");
const mc = (run, test, rung) => R.mc.find(r => r.run === run && r.test === test && r.rung === rung);
const dot = c => `<i style="color:${c}"></i>`;
function stepHist(h, x, y, color, op, upto) {
  const counts = upto || h.counts;
  const pts = counts.map((c, i) => `L${x(h.edges[i])} ${y(c)}L${x(h.edges[i + 1])} ${y(c)}`).join("");
  return `<path d="M${x(h.edges[0])} ${y(0)}${pts}L${x(h.edges.at(-1))} ${y(0)}Z" fill="${color}" fill-opacity="${op}" stroke="${color}" stroke-width="1.4"/>`;
}
const readouts = items => `<div class="readrow">${items.map(([l, v, c]) => `<div class="readout" style="--accent:${c || C.mint}"><span>${l}</span><strong>${v}</strong></div>`).join("")}</div>`;
let rng = 7;
const rand = () => (rng = (rng * 16807) % 2147483647) / 2147483647;

// ------------------------------------------------------------------------------- tooltip
const tip = document.createElement("div");
tip.className = "sv-tip";
document.body.append(tip);
document.addEventListener("mousemove", e => {
  const t = e.target.closest && e.target.closest("[data-tip]");
  if (!t || g("sectionView").hidden) { tip.style.display = "none"; return; }
  tip.innerHTML = t.dataset.tip; tip.style.display = "block";
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 330) + "px"; tip.style.top = (e.clientY + 14) + "px";
});

// ------------------------------------------------------------------------------- shared charts
function piBars(test, run) {
  const rows = RUNGS.map(r => mc(run, test, r)), x = i => 70 + i * 120, y = logs(3e-4, 1, 190, 16);
  let b = [1e-3, 1e-2, 1e-1, 1].map(v => `<path d="M40 ${y(v)}H420" stroke="#2a3845" stroke-dasharray="3 4"/><text x="34" y="${y(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("");
  b += `<rect x="40" y="${y(0.01)}" width="380" height="${190 - y(0.01)}" fill="${C.good}" opacity=".07"/>`;
  rows.forEach((r, i) => {
    const top = y(Math.max(r.pi, 3e-4)), c = RC[r.rung];
    b += `<rect x="${x(i) - 26}" y="${top}" width="52" height="${190 - top}" rx="4" fill="${c}" opacity="${r.reject ? .95 : .45}" data-tip="${RN[r.rung]}: π = ${pct(r.pi)} [${pct(r.lo)}, ${pct(r.hi)}], Holm p = ${r.holm}"/>
      <text x="${x(i)}" y="${top - 6}" text-anchor="middle" class="val">${r.k === 0 ? "0/" + r.n.toLocaleString("en-US") : pct(r.pi, r.pi < .1 ? 2 : 1)}</text>
      <text x="${x(i)}" y="208" text-anchor="middle">${RN[r.rung]}</text>
      <text x="${x(i)}" y="222" text-anchor="middle" style="fill:${r.relevant ? C.good : r.reject ? C.warn : "#7f91a4"}">${r.relevant ? "relevant" : r.reject ? "significant" : "n.s."}</text>`;
  });
  return svg(430, 228, b, `${test}: share of shuffles at least native`);
}
function holmChart() {
  const rows = RUNGS.map(r => mc("confirm-h1", "H1 response", r)), ord = [...rows.keys()].sort((a, b) => rows[a].p - rows[b].p);
  const thr = {}; ord.forEach((i, j) => thr[i] = [0.01, 0.0125, 0.0167][j]);
  const x = logs(1e-4, .3, 90, 410), y = i => 26 + i * 40;
  let b = [1e-4, 1e-3, 1e-2, 1e-1].map(v => `<path d="M${x(v)} 8V136" stroke="#2a3845" stroke-dasharray="3 4"/><text x="${x(v)}" y="152" text-anchor="middle">${v >= .01 ? v * 100 + "%" : v}</text>`).join("");
  rows.forEach((r, i) => {
    const pass = r.p <= thr[i];
    b += `<text x="82" y="${y(i) + 4}" text-anchor="end" class="lbl">${RN[r.rung]}</text><path d="M${x(thr[i])} ${y(i) - 12}V${y(i) + 12}" stroke="#fff" stroke-dasharray="2 2"/>
      <circle cx="${x(Math.max(r.p, 1e-4))}" cy="${y(i)}" r="7" fill="${pass ? C.good : "#0a141d"}" stroke="${pass ? C.good : C.bad}" stroke-width="2" data-tip="${RN[r.rung]}: p = ${r.p} vs cut-off ${pct(thr[i])}"/>
      <text x="${x(Math.max(r.p, 1e-4)) + 12}" y="${y(i) + 4}" class="val">p ${r.p}</text>`;
  });
  return svg(430, 160, b, "Holm cut-offs for confirmatory H1");
}
function calChart() {
  const names = Object.keys(R.calibration), cols = ["#9aa5b1", "#7b8794", C.r3, C.r4, C.r5], y = lin(0, 130, 160, 10), bw = 76;
  let b = grid(y, [0, 50, 100], 36, 420) + `<path d="M36 ${y(100)}H420" stroke="#fff" stroke-dasharray="5 4" opacity=".6"/>`;
  ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"].forEach((lab, k) => {
    names.forEach((n, j) => { const v = R.calibration[n].ranks[k]; b += `<rect x="${42 + k * bw + j * 13}" y="${y(v)}" width="11" height="${y(0) - y(v)}" fill="${cols[j]}" data-tip="${RN[n]}, ${lab}: ${v} of 500 (expected 100)"/>`; });
    b += `<text x="${42 + k * bw + 32}" y="176" text-anchor="middle">${lab}</text>`;
  });
  b += names.map((n, j) => `<rect x="${36 + j * 78}" y="188" width="9" height="9" fill="${cols[j]}"/><text x="${49 + j * 78}" y="197">${RN[n].replace("Rung ", "r")} ${pct(R.calibration[n].fpr, 1)}</text>`).join("");
  return svg(430, 204, b, "Known-null calibration");
}
function powerChart() {
  const cs = R.power.curves, B = cs[0].B, x = logs(B[0], B.at(-1), 40, 300), y = lin(0, 1, 170, 12), dash = {"H1 response": "", "NMF separability": "6 4", "lesion DDI": "2 3"};
  let b = grid(y, [0, .5, 1], 40, 300) + B.map(v => `<text x="${x(v)}" y="186" text-anchor="middle">${v >= 1000 ? v / 1000 + "k" : v}</text>`).join("");
  cs.forEach((c, i) => {
    const p = c.B.map((v, j) => [x(v), y(c.power[j])]);
    b += `<path d="M${p.join("L")}" fill="none" stroke="${RC[c.rung]}" stroke-width="2.2" stroke-dasharray="${dash[c.test]}"/>` + p.map(([a, d], j) => `<circle cx="${a}" cy="${d}" r="3" fill="${RC[c.rung]}" data-tip="${c.test}, ${RN[c.rung]} (π ${pct(c.pi)}): power ${c.power[j]} at ${c.B[j]} draws"/>`).join("");
    b += `<path d="M308 ${18 + i * 18}h18" stroke="${RC[c.rung]}" stroke-width="2.2" stroke-dasharray="${dash[c.test]}"/><text x="330" y="${22 + i * 18}">${c.test.replace(" response", "").replace("NMF ", "")} ${RN[c.rung].replace("Rung ", "r")}</text>`;
  });
  return svg(430, 192, b, "Holm power versus draws");
}
function hubChart(rung) {
  const hubs = Object.entries(R.hists.ddi_hubs), cols = ["#9aa5b1", RC[rung]], x = lin(-25, 35, 30, 420);
  const maxC = Math.max(...hubs.flatMap(([, h]) => h[rung].counts)), y = v => v <= 0 ? 200 : 200 - Math.log10(v + 1) / Math.log10(maxC + 1) * 130;
  let b = [-20, 0, 20].map(v => `<text x="${x(v)}" y="214" text-anchor="middle">${v}</text>`).join("");
  hubs.forEach(([name, h], k) => {
    const hh = h[rung], row = mc(k ? "confirm-lesion" : "full-1000", "lesion DDI", rung);
    b += stepHist(hh, x, y, cols[k], .28) + `<path d="M${x(hh.native)} 62V200" stroke="${cols[k]}" stroke-width="1.8" stroke-dasharray="5 3"/>`;
    b += `<rect x="30" y="${8 + k * 18}" width="10" height="10" fill="${cols[k]}"/><text x="46" y="${17 + k * 18}">${name}: mean ${num(hh.mean, 1)} Hz · π ${pct(row.pi, 1)} · Holm ${row.holm}</text>`;
  });
  b += `<path d="M${x(14.12)} 58V200" stroke="${C.native}" stroke-width="2"/><text x="46" y="52" style="fill:${C.native}">red: native, 32 seeds (14.1 Hz)</text>`;
  return svg(430, 222, b, "Lesion DDI null for two hubs");
}
function regimeChart() {
  const rows = R.validation.regime, x = v => 150 + Math.log10(Math.max(v, .05) / .05) / Math.log10(600 / .05) * 270, h = 21;
  let b = [.1, 1, 10, 100].map(v => `<path d="M${x(v)} 4V${8 + rows.length * h}" stroke="#1f2b37" stroke-dasharray="3 4"/><text x="${x(v)}" y="${22 + rows.length * h}" text-anchor="middle">${v}</text>`).join("");
  b += `<path d="M${x(400)} 4V${8 + rows.length * h}" stroke="#fff" stroke-dasharray="2 3" opacity=".6"/><text x="${x(400)}" y="${22 + rows.length * h}" text-anchor="middle">400</text>`;
  rows.forEach((r, i) => {
    const yy = 6 + i * h;
    b += `<text x="144" y="${yy + 12}" text-anchor="end" class="lbl" style="font-size:12px">${esc(r.group)}</text><rect x="150" y="${yy + 3}" width="${Math.max(1, x(r.mean) - 150)}" height="11" rx="3" fill="${r.mean > 100 ? C.bad : C.r3}" data-tip="${esc(r.group)}: mean ${num(r.mean, 1)} Hz, median ${num(r.median, 1)} Hz${r.published ? ` · published ${r.published[0]}–${r.published[1]} Hz` : ""}"/><circle cx="${x(r.median)}" cy="${yy + 8}" r="3" fill="#fff"/>`;
    if (r.published) b += `<rect x="${x(Math.max(r.published[0], .05))}" y="${yy - 1}" width="${x(r.published[1]) - x(Math.max(r.published[0], .05))}" height="3" fill="${C.good}"/>`;
  });
  return svg(430, 30 + rows.length * h, b, "Spontaneous rates");
}
function mechChart() {
  const rows = R.validation.mech, x = lin(0, 24, 170, 410), h = 24;
  const col = l => l.includes("DPM") ? C.good : l.startsWith("lesion A") || l.includes("other") ? C.bad : l.includes("KC→MBON") ? "#2b8cbe" : C.grey;
  let b = [0, 10, 20].map(v => `<path d="M${x(v)} 4V${6 + rows.length * h}" stroke="#1f2b37"/><text x="${x(v)}" y="${20 + rows.length * h}" text-anchor="middle">${v} Hz</text>`).join("");
  rows.forEach((r, i) => { const yy = 6 + i * h; b += `<text x="164" y="${yy + 13}" text-anchor="end" class="lbl" style="font-size:12px">${esc(r.label)}</text><rect x="170" y="${yy + 3}" width="${x(r.value) - 170}" height="14" rx="3" fill="${col(r.label)}" data-tip="${esc(r.label)}: ${r.value} Hz"/><text x="${x(r.value) + 5}" y="${yy + 14}" class="val">${num(r.value, 1)}</text>`; });
  return svg(430, 28 + rows.length * h, b, "Mechanism of the gamma KC lesion effect");
}
function forest(test) {
  const order = ["full-100-reanalysis", "full-1000", "confirm-h1", "confirm-lesion"].filter(r => R.mc.some(m => m.test === test && m.run === r));
  const lab = {"full-100-reanalysis": "100 draws", "full-1000": "1,000 draws", "confirm-h1": "Confirm. A", "confirm-lesion": "Confirm. B"};
  const x = logs(3e-4, 1, 130, 420); let y = 10, b = "";
  const H = RUNGS.length * (order.length * 18 + 12) + 4;
  b += `<rect x="${x(3e-4)}" y="4" width="${x(.01) - x(3e-4)}" height="${H}" fill="${C.good}" opacity=".08"/>`;
  for (const rung of RUNGS) {
    b += `<text x="4" y="${y + 10}" class="lbl" style="font-size:12px;font-weight:600;fill:${RC[rung]}">${RN[rung]}</text>`;
    for (const run of order) {
      const r = R.mc.find(m => m.test === test && m.run === run && m.rung === rung); if (!r) continue;
      b += `<text x="124" y="${y + 10}" text-anchor="end">${lab[run]}</text><path d="M${x(Math.max(r.lo, 3e-4))} ${y + 6}H${x(Math.max(r.hi, 3e-4))}" stroke="${RC[rung]}" stroke-width="2"/>
        <circle cx="${x(Math.max(r.pi, 3e-4))}" cy="${y + 6}" r="5" fill="${r.reject ? RC[rung] : "#0a141d"}" stroke="${RC[rung]}" stroke-width="2" data-tip="${test} · ${RN[rung]} · ${lab[run]}: k = ${r.k}/${r.n}, π = ${pct(r.pi)} [${pct(r.lo)}, ${pct(r.hi)}], Holm ${r.holm}"/>`;
      y += 18;
    }
    y += 12;
  }
  b += [1e-3, 1e-2, 1e-1, 1].map(v => `<text x="${x(v)}" y="${y + 8}" text-anchor="middle">${v * 100}%</text>`).join("");
  return svg(430, y + 14, b, `π for ${test}`);
}
function nativeChart() {
  const cells = [["A_vinegar", "A→vin"], ["A_looming", "A→loom"], ["B_vinegar", "B→vin"], ["B_looming", "B→loom"], ["ddi", "DDI"]];
  const vals = cells.map(([k]) => k === "ddi" ? R.native.ddi : R.native.seeds[k]), all = vals.flat();
  const y = lin(Math.min(...all) - 1, Math.max(...all) + 2, 210, 10), x = i => 70 + i * 80;
  let b = grid(y, [-5, 0, 5, 10, 15, 20, 25].filter(v => v > Math.min(...all) - 1 && v < Math.max(...all) + 2), 36, 420) + `<path d="M36 ${y(0)}H420" stroke="#8a99a8"/>`;
  cells.forEach(([k, lab], i) => {
    const v = vals[i], m = v.reduce((a, c) => a + c, 0) / v.length, sd = Math.sqrt(v.reduce((a, c) => a + (c - m) ** 2, 0) / (v.length - 1)), h = 2.04 * sd / Math.sqrt(v.length);
    const c = k === "ddi" ? C.native : k.startsWith("A") ? C.violet : C.good;
    v.forEach((z, j) => b += `<circle cx="${x(i) + ((j * 37) % 25 - 12)}" cy="${y(z)}" r="2.6" fill="${c}" opacity=".55"/>`);
    b += `<path d="M${x(i) + 20} ${y(m - h)}V${y(m + h)}" stroke="#fff" stroke-width="2"/><rect x="${x(i) + 14}" y="${y(m) - 2}" width="12" height="4" fill="#fff" data-tip="${lab}: ${num(m, 2)} Hz [${num(m - h, 2)}, ${num(m + h, 2)}]"/><text x="${x(i)}" y="228" text-anchor="middle">${lab}</text><text x="${x(i) + 28}" y="${y(m) + 4}" class="val">${num(m, 1)}</text>`;
  });
  return svg(430, 236, b, "Native lesion deficits per seed");
}
function summaryMatrix() {
  const tests = [["H1 response", "confirm-h1", "H1"], ["NMF separability", "confirm-h1", "Separability"], ["lesion DDI", "confirm-lesion", "Lesion DDI"]];
  return `<table class="matrix"><tr><th></th>${RUNGS.map(r => `<th>${RN[r]}<br>${{rung3_degree_strength_swap: "degree", rung4_region_swap: "region", rung5_spatial_swap: "spatial"}[r]}</th>`).join("")}</tr>` +
    tests.map(([t, run, lab]) => `<tr><th class="rowh">${lab}</th>${RUNGS.map(r => { const m = mc(run, t, r), cls = m.relevant ? "g" : (m.pi > 0 && m.pi <= .025) ? "y" : "n";
      return `<td class="${cls}" data-tip="${lab} · ${RN[r]}: π ${pct(m.pi)}, Holm ${m.holm}">${m.pi === 0 ? "0/" + m.n.toLocaleString("en-US") : pct(m.pi, m.pi < .1 ? 2 : 1)}</td>`; }).join("")}</tr>`).join("") + "</table>";
}
function seedChart() {
  const hs = R.native.history, s = R.native.summary.ddi, x = i => 60 + i * 110, y = lin(0, 24, 120, 10);
  let b = grid(y, [0, 10, 20], 36, 420) + `<rect x="36" y="${y(s.hi)}" width="384" height="${y(s.lo) - y(s.hi)}" fill="${C.good}" opacity=".1"/><text x="40" y="${y(s.hi) + 12}" style="fill:${C.good}">32-seed 95% CI</text>`;
  hs.forEach((d, i) => b += `<circle cx="${x(i)}" cy="${y(d.ddi)}" r="5" fill="${C.native}" data-tip="${d.seeds} seeds: DDI ${d.ddi} Hz"/><text x="${x(i) + 8}" y="${y(d.ddi) + 4}" class="val">${d.ddi}</text><text x="${x(i)}" y="138" text-anchor="middle">${d.seeds} seeds</text>`);
  return svg(430, 146, b, "Native DDI estimate by seeds");
}
function scaleChart(task) {
  const rows = R.rl.scale, x = lin(0, 1, 150, 400), h = 22;
  const col = k => k === "pilot_top1" ? C.violet : k === "native" ? C.native : k === "random_weights" ? C.orange : (RC[k] || "#55606c");
  let b = [0, .5, 1].map(v => `<path d="M${x(v)} 4V${6 + rows.length * h}" stroke="#1f2b37"/><text x="${x(v)}" y="${20 + rows.length * h}" text-anchor="middle">${v * 100}%</text>`).join("");
  rows.forEach((r, i) => { const v = r[task] ?? 0, yy = 6 + i * h; b += `<text x="144" y="${yy + 12}" text-anchor="end" class="lbl" style="font-size:12px">${esc(r.label)}</text><rect x="150" y="${yy + 2}" width="${Math.max(2, x(v) - 150)}" height="13" rx="3" fill="${col(r.key)}" data-tip="${esc(r.label)}: ${pct(v, 0)} of target"/><text x="${Math.max(x(v), 152) + 5}" y="${yy + 13}" class="val">${v === 0 && /rung[12]/.test(r.key) ? "fails guard" : pct(v, 0)}</text>`; });
  return svg(430, 28 + rows.length * h, b, "Performance scale");
}
function untrainedChart() {
  const rows = R.rl.untrained, ser = [...RUNGS, "rl"], cols = [C.r3, C.r4, C.r5, C.violet], x = lin(-4, 4, 130, 420), gh = 58;
  let b = [-4, -2, 0, 2, 4].map(v => `<path d="M${x(v)} 4V${6 + rows.length * gh}" stroke="${v === 0 ? "#8a99a8" : "#1f2b37"}"/><text x="${x(v)}" y="${20 + rows.length * gh}" text-anchor="middle">${v === 0 ? "1×" : v > 0 ? 2 ** v + "×" : "1/" + 2 ** -v}</text>`).join("");
  rows.forEach((r, i) => {
    const y0 = 6 + i * gh; b += `<text x="124" y="${y0 + 28}" text-anchor="end" class="lbl" style="font-size:12px">${esc(r.task.replace("_", " "))}</text>`;
    ser.forEach((s, k) => { const v = r[s]; if (v == null) return; const l = Math.max(-4, Math.min(4, Math.log2(v))), a = x(Math.min(0, l)), e = x(Math.max(0, l));
      b += `<rect x="${a}" y="${y0 + k * 12}" width="${Math.max(1.5, e - a)}" height="10" rx="2" fill="${cols[k]}" data-tip="${esc(r.task)} · ${s === "rl" ? "RL" : RN[s]}: ${num(v, 2)}× native"/>`; });
  });
  b += ser.map((s, k) => `<rect x="${130 + k * 72}" y="${28 + rows.length * gh}" width="9" height="9" fill="${cols[k]}"/><text x="${142 + k * 72}" y="${37 + rows.length * gh}">${s === "rl" ? "RL" : RN[s]}</text>`).join("");
  return svg(430, 44 + rows.length * gh, b, "Untrained tasks relative to native");
}
function traceChart(t) {
  const ts = R.appendix.time_s, norm = v => { const base = v.filter((_, i) => ts[i] < 0), m0 = base.reduce((a, c) => a + c, 0) / base.length, d = v.map(z => z - m0), m = Math.max(...d.map(Math.abs)) || 1; return d.map(z => z / m); };
  const x = lin(ts[0], ts.at(-1), 40, 420), y = lin(-1.1, 1.1, 170, 12), line = (v, c, w, o = 1) => `<path d="M${v.map((z, i) => [x(ts[i]), y(z)]).join("L")}" fill="none" stroke="${c}" stroke-width="${w}" opacity="${o}"/>`;
  const fly = norm(traces.fly_trace), model = norm(R.appendix.model_trace);
  let b = grid(y, [-1, 0, 1], 40, 420) + `<rect x="${x(0)}" y="10" width="${x(ts.at(-1)) - x(0)}" height="162" fill="${C.orange}" opacity=".05"/><path d="M${x(0)} 10V172" stroke="${C.orange}" stroke-dasharray="4 4"/>`;
  traces.individual.forEach(v => b += line(norm(v), C.bad, 1.1, .3));
  b += line(fly, C.bad, 2.4) + line(model, C.violet, 2.4);
  const i = Math.max(1, ts.findIndex(z => z >= t)), f = (t - ts[i - 1]) / (ts[i] - ts[i - 1]), at = v => v[i - 1] + (v[i] - v[i - 1]) * f;
  b += `<path d="M${x(t)} 8V174" stroke="#fff" opacity=".7"/><circle cx="${x(t)}" cy="${y(at(fly))}" r="5" fill="${C.bad}" stroke="#fff" stroke-width="2"/><circle cx="${x(t)}" cy="${y(at(model))}" r="5" fill="${C.violet}" stroke="#fff" stroke-width="2"/>`;
  b += `<text x="40" y="190">−0.88 s</text><text x="${x(0)}" y="190" text-anchor="middle">odour onset</text><text x="420" y="190" text-anchor="end">+0.88 s</text>`;
  return {svg: svg(430, 196, b, "Normalised gamma KC response"), fly: at(fly), model: at(model)};
}
function verdictBar() {
  const n = {agrees: 0, partial: 0, disagrees: 0, "n/c": 0}; R.validation.lit.forEach(r => n[r.verdict]++);
  const L = {agrees: ["agree", C.good], partial: ["partial", C.warn], disagrees: ["disagree", C.bad], "n/c": ["n/c", "#8794a3"]};
  return `<div class="verdictbar">${Object.entries(n).map(([k, v]) => `<div style="flex:${v};background:${L[k][1]}" data-tip="${v} of ${R.validation.lit.length}: ${L[k][0]}">${v} ${L[k][0]}</div>`).join("")}</div>`;
}

// ------------------------------------------------------------------------------- toy network (shuffling)
const TOY = {pos: [[.15,.80],[.30,.92],[.22,.62],[.38,.72],[.62,.86],[.78,.94],[.70,.68],[.86,.74],[.40,.22],[.55,.12],[.62,.34],[.30,.38]],
  region: [0,0,0,0,1,1,1,1,2,2,2,2], sign: [1,1,-1,1,1,-1,1,1,1,1,-1,1],
  edges: [[0,1,2],[0,3,1],[1,3,2],[2,0,1],[3,4,2],[3,6,1],[4,5,1],[5,7,2],[6,7,1],[7,10,2],[6,10,1],[10,9,2],[9,8,1],[8,11,1],[11,2,2],[2,11,1],[4,6,2],[1,4,1]]};
const dist = (i, j) => Math.hypot(TOY.pos[i][0] - TOY.pos[j][0], TOY.pos[i][1] - TOY.pos[j][1]);
function swapSequence(kind) {
  rng = 7; const n = TOY.pos.length, states = [{E: TOY.edges.map(e => [...e]), changed: []}];
  if (kind === "rung1" || kind === "rung2") {
    const E = TOY.edges.map(e => [...e]), used = new Set(E.map(([a, b]) => a + "," + b));
    E.forEach((e, idx) => {
      used.delete(e[0] + "," + e[1]);
      for (;;) {
        const c = kind === "rung1" ? [...Array(n).keys()] : [...Array(n).keys()].filter(i => TOY.sign[i] === TOY.sign[e[0]]);
        const pre = c[Math.floor(rand() * c.length)], post = Math.floor(rand() * n);
        if (pre !== post && !used.has(pre + "," + post)) { used.add(pre + "," + post); E[idx] = [pre, post, e[2]]; break; }
      }
      states.push({E: E.map(x => [...x]), changed: [idx]});
    });
    return states;
  }
  const E = TOY.edges.map(e => [...e]), occ = new Set(E.map(([a, b]) => a + "," + b));
  for (let t = 0; t < 6000 && states.length < 13; t++) {
    const i = Math.floor(rand() * E.length), j = Math.floor(rand() * E.length), [a, b, w1] = E[i], [c, d, w2] = E[j];
    if (i === j || w1 !== w2 || new Set([a, b, c, d]).size < 4 || occ.has(a + "," + d) || occ.has(c + "," + b)) continue;
    if ((kind === "rung4" || kind === "rung5") && TOY.region[b] !== TOY.region[d]) continue;
    if (kind === "rung5" && (dist(a, d) > .33 || dist(c, b) > .33)) continue;
    occ.delete(a + "," + b); occ.delete(c + "," + d); occ.add(a + "," + d); occ.add(c + "," + b);
    E[i] = [a, d, w1]; E[j] = [c, b, w2];
    states.push({E: E.map(x => [...x]), changed: [i, j]});
  }
  return states;
}
function invariants(E) {
  const deg = (es, k) => { const v = Array(TOY.pos.length).fill(0); es.forEach(e => v[e[k]] += e[2]); return v.join(","); };
  const pairs = es => es.map(([a, b, w]) => TOY.region[a] + ">" + TOY.region[b] + ":" + w).sort().join("|");
  const exc = es => es.filter(([a]) => TOY.sign[a] > 0).reduce((s, e) => s + e[2], 0);
  return {strength: deg(E, 0) === deg(TOY.edges, 0) && deg(E, 1) === deg(TOY.edges, 1), regions: pairs(E) === pairs(TOY.edges),
    local: E.every(([a, b]) => dist(a, b) <= .33 || TOY.edges.some(([c, d]) => c === a && d === b)), ei: exc(E) === exc(TOY.edges)};
}
function toyScene(states, step) {
  const st = states[Math.min(step, states.length - 1)], base = new Set(TOY.edges.map(([a, b]) => a + "," + b));
  const X = p => 70 + p[0] * 540, Y = p => 40 + (1 - p[1]) * 360;
  const boxes = [[.06,.52,.42,.48],[.53,.58,.42,.44],[.2,.02,.52,.44]], rc = ["#1d3a55", "#4a3420", "#1d4a32"];
  let b = boxes.map(([x0, y0, w, h], k) => `<rect x="${70 + x0 * 540}" y="${40 + (1 - y0 - h) * 360}" width="${w * 540}" height="${h * 360}" rx="18" fill="${rc[k]}" opacity=".6"/><text x="${78 + x0 * 540}" y="${58 + (1 - y0 - h) * 360}" class="lbl" opacity=".75">region ${"abc"[k]}</text>`).join("");
  b += `<defs><marker id="sah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="context-stroke"/></marker></defs>`;
  st.E.forEach(([a, bb, w], idx) => {
    const p = TOY.pos[a], q = TOY.pos[bb], moved = !base.has(a + "," + bb), now = st.changed.includes(idx);
    const x1 = X(p), y1 = Y(p), x2 = X(q), y2 = Y(q), dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1;
    const sx = x1 + dx / L * 14, sy = y1 + dy / L * 14, ex = x2 - dx / L * 15, ey = y2 - dy / L * 15, cx = (sx + ex) / 2 - dy / L * 22, cy = (sy + ey) / 2 + dx / L * 22;
    if (now) b += `<path d="M${sx} ${sy}Q${cx} ${cy} ${ex} ${ey}" fill="none" stroke="#fff" stroke-width="${6 + w * 2}" opacity=".18"/>`;
    b += `<path d="M${sx} ${sy}Q${cx} ${cy} ${ex} ${ey}" fill="none" stroke="${now ? "#fff" : moved ? C.orange : "#8fa3b5"}" stroke-width="${1 + w * 1.1}" marker-end="url(#sah)" opacity=".95"/>`;
  });
  TOY.pos.forEach((p, i) => b += `<circle cx="${X(p)}" cy="${Y(p)}" r="11" fill="${TOY.sign[i] > 0 ? "#eaf3f9" : "#141c25"}" stroke="#eaf3f9" stroke-width="2" data-tip="Neuron ${i} · region ${"abc"[TOY.region[i]]} · ${TOY.sign[i] > 0 ? "excitatory" : "inhibitory"}"/>`);
  return svg(720, 480, b, "Toy network shuffle");
}

// ------------------------------------------------------------------------------- statistics: draw-by-draw null
function drawOrder(rung) {
  const h = R.hists.H1[rung], row = mc("confirm-h1", "H1 response", rung), above = h.counts.map((_, i) => h.edges[i] >= h.native);
  let kAbove = h.counts.reduce((s, c, i) => s + (above[i] ? c : 0), 0); const straddle = h.edges.findIndex((e, i) => e < h.native && h.edges[i + 1] > h.native);
  const draws = [];
  h.counts.forEach((c, i) => { for (let j = 0; j < c; j++) draws.push({bin: i, exceed: above[i]}); });
  if (straddle >= 0) { let need = Math.max(0, row.k - kAbove); for (const d of draws) if (d.bin === straddle && need > 0) { d.exceed = true; need--; } }
  rng = 101; for (let i = draws.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [draws[i], draws[j]] = [draws[j], draws[i]]; }
  return {h, draws, row};
}

// ------------------------------------------------------------------------------- RL training scene
function rlScene(it) {
  const H = R.rl.history, x = lin(1, H.length, 70, 680);
  const y1 = lin(-1.4, 1, 196, 44), y2 = lin(.6, 1.7, 396, 250);
  const path = (key, y) => `M${H.map(d => [x(d.it), y(d[key])]).join("L")}`;
  let b = `<text x="200" y="30" class="big">Training reward</text>` + grid(y1, [-1, 0, 1], 70, 680);
  b += `<path d="${path("best", y1)}" stroke="${C.orange}" stroke-width="2" stroke-dasharray="5 3" fill="none"/><path d="${path("base", y1)}" stroke="#8a99a8" stroke-width="2" fill="none"/><path d="${path("mean", y1)}" stroke="${C.violet}" stroke-width="3" fill="none"/>`;
  b += `<text x="70" y="236" class="big">Task response ÷ untuned (target band shaded)</text>` + `<rect x="70" y="${y2(1.5)}" width="610" height="${y2(1) - y2(1.5)}" fill="${C.mint}" opacity=".08"/>` + grid(y2, [.8, 1, 1.5], 70, 680, v => v + "×");
  b += `<path d="${path("loom", y2)}" stroke="${C.native}" stroke-width="2.6" fill="none"/><path d="${path("vin", y2)}" stroke="${C.mint}" stroke-width="2.6" fill="none"/>`;
  b += H.map(d => `<text x="${x(d.it)}" y="414" text-anchor="middle">${d.it}</text>`).join("") + `<text x="375" y="430" text-anchor="middle">iteration</text>`;
  const i = Math.max(0, Math.min(H.length - 1, Math.floor(it) - 1)), f = Math.min(1, Math.max(0, it - 1 - i)), nx = Math.min(H.length - 1, i + 1);
  const at = k => H[i][k] + (H[nx][k] - H[i][k]) * f, cx = x(it);
  b += `<path d="M${cx} 40V400" stroke="#fff" opacity=".6"/>` + [["mean", y1, C.violet], ["base", y1, "#8a99a8"], ["loom", y2, C.native], ["vin", y2, C.mint]].map(([k, y, c]) => `<circle cx="${cx}" cy="${y(at(k))}" r="5" fill="${c}" stroke="#fff" stroke-width="2"/>`).join("");
  return {svg: svg(720, 480, b, "RL training curves"), at};
}

// ------------------------------------------------------------------------------- the views
const HYP = [
  ["H1", "Native wiring gives a larger sensory response (looming + vinegar) than rung-r shuffles", "Native is exchangeable with rung-r shuffles", "Monte Carlo rank test, Holm over 5 rungs", "good", "Rung 5 significant & relevant", "H1 response", "confirm-h1"],
  ["H-SEP", "Tasks recruit more distinct NMF latent patterns in native than in shuffles", "Exchangeable with shuffles", "Monte Carlo rank test, Holm", "good", "Rung 3 significant & relevant", "NMF separability", "confirm-h1"],
  ["H-DDI", "Native lesion double-dissociation index exceeds shuffles (lesion pattern is wiring-specific)", "Exchangeable with shuffles", "Monte Carlo rank test, Holm", "bad", "Not replicated (hub-dependent)", "lesion DDI", "confirm-lesion"],
  ["H-NAT", "On native wiring, mean DDI > 0: each lesion impairs its own task more than the other", "Per-seed DDIs symmetric about 0", "Exact one-sided sign-flip", "good", "DDI 14.1 Hz, p = 10⁻⁴"],
  ["H-X", "Double dissociation: both lesions impair their own task and both brackets > 0", "–", "Crossover criterion", "warn", "No crossover → single dissociation"],
  ["H-LAT", "Latent (NMF) DDI exceeds shuffles", "Exchangeable with shuffles", "Rank test (descriptive)", "nc", "No rung (π 70–81%)", "latent DDI", "confirm-lesion"],
  ["H-APP", "Simulated γ KC vinegar responses match recorded flies", "Group labels exchangeable", "Exact permutation, Wasserstein (descriptive)", "bad", "Differ (p = 0.007), 3 flies"],
  ["H-RL", "random < native < RL on task performance", "–", "Rank test + paired sign-flip", "good", "Holds on task performance"],
];
const FUT = [["Fix the model, pre-registered", "Correct DPM's sign; neuromodulators as modulatory; graded/adapting units for APL, DPM and the giant fibre; realistic resting mushroom-body rates."],
  ["Multi-hub robustness", "20 independent hubs × 50 shuffles at rungs 4–5; combine p-values with 2 × mean; measure hub-to-hub spread."],
  ["Second connectome", "Re-run the ladder on FlyWire (female) to separate wiring principles from one specimen."],
  ["Anchor to recordings", "Compare with whole-brain imaging (Brezovec 2024; Aimon 2019); fit per-cell-type parameters; native-vs-shuffle fit gap."],
  ["Random vs native starts", "Train the same learner from random, matched-statistics, rung 3–5 and native graphs; compare efficiency."],
  ["More flies", "About 15 recorded flies for 80% power on the γ KC comparison (currently 3)."]];

const V = {};
V.hypotheses = {
  title: "Hypotheses", sub: "Eight pre-registered questions, each with a null, a test and an outcome", panel: "Selected hypothesis",
  phase: "Pre-registered", caption: "8 hypotheses · one-sided tests", small: "click a hypothesis", source: "Rules fixed before the confirmatory data were seen · IMPLEMENTATION_PLAN.md",
  state: {sel: 0},
  scene(s) {
    let b = "";
    HYP.forEach(([id, alt, , , cls, out], i) => {
      const col = i % 2, row = Math.floor(i / 2), x = 30 + col * 340, y = 54 + row * 94, c = {good: C.good, warn: C.warn, bad: C.bad, nc: "#8794a3"}[cls], sel = i === s.sel;
      b += `<g data-click="${i}"><rect x="${x}" y="${y}" width="320" height="84" rx="14" fill="${sel ? "#173535" : "#101923"}" stroke="${sel ? C.mint : "#283441"}" stroke-width="${sel ? 2 : 1}"/>
        <rect x="${x}" y="${y}" width="5" height="84" rx="2" fill="${c}"/><text x="${x + 18}" y="${y + 26}" class="big" style="fill:${C.violet}">${id}</text>
        <text x="${x + 302}" y="${y + 26}" text-anchor="end" class="val" style="fill:${c}">${esc(out)}</text>`;
      const words = alt.split(" "); let line = "", ly = y + 50, n = 0;
      for (const w of words) { if ((line + w).length > 46 && n < 1) { b += `<text x="${x + 18}" y="${ly}" class="lbl">${esc(line)}</text>`; line = ""; ly += 18; n++; } line += w + " "; }
      b += `<text x="${x + 18}" y="${ly}" class="lbl">${esc(line.length > 50 ? line.slice(0, 48) + "…" : line)}</text></g>`;
    });
    return svg(720, 480, b, "Hypothesis board");
  },
  click(s, i) { s.sel = +i; },
  tabs: [["detail", "Detail", s => { const h = HYP[s.sel], c = {good: "good", warn: "warn", bad: "bad", nc: "nc"}[h[4]];
      return `<div class="detail"><div><span class="chip ${c}">${esc(h[5])}</span></div><p><b>${h[0]}</b> — ${esc(h[1])}</p><p><span class="small">Null H₀</span><br>${esc(h[2])}</p><p><span class="small">Test</span><br>${esc(h[3])}</p></div>
        <p>A rung is <b>rejected</b> when its Holm-adjusted p ≤ 0.05. An effect is <b>relevant</b> when it is rejected <em>and</em> the upper 95% Clopper–Pearson bound of π (share of shuffles ≥ native) is ≤ 1%.</p>`; }],
    ["evidence", "Evidence", s => { const h = HYP[s.sel];
      if (h[6]) return `<div class="chart">${piBars(h[6], h[7])}</div><p class="small">Confirmatory π per rung (log scale). Green band: relevance region. Opaque bars: Holm-significant.</p>`;
      if (h[0] === "H-NAT" || h[0] === "H-X") { const sm = R.native.summary; return readouts([["DDI (32 seeds)", num(sm.ddi.mean, 1) + " Hz", C.native], ["sign-flip p", "10⁻⁴"], ["d′(B, looming)", num(sm.B_looming_threat.mean, 1)], ["d′(A, vinegar)", num(sm.A_vinegar.mean, 1), C.violet]]) + `<div class="chart">${nativeChart()}</div>`; }
      if (h[0] === "H-APP") return readouts([["permutation p", R.appendix.permutation_p, C.bad], ["shape r", R.appendix.shape_r], ["recorded flies", "3"]]) + `<div class="chart">${traceChart(.4).svg}</div>`;
      return `<div class="chart">${scaleChart("overall")}</div>`; }]],
  methods: `<h3>Direction</h3><p>Every alternative says the native brain scores higher than its null, so all tests are one-sided.</p><h3>Families</h3><p>H1, H-SEP and H-DDI each test five rungs; Holm's step-down procedure controls the family-wise error at α = 0.05. Rungs 1–2 always fail the activity guard (p = 1), so the three informative rungs face cut-offs of 1%, 1.25% and 1.67%.</p><h3>Pre-registration</h3><p>The activity-guard floor, task set, calibration seed, run designs, relevance rule and expected power were committed before the confirmatory rerun. Latent DDI, courtship and the γ KC appendix are descriptive.</p>`,
};

V.simulation = {
  title: "Is the data accurate? How we simulate", sub: "MaleCNS wiring → paired leaky integrate-and-fire simulation → readout", panel: "Simulation", tag: "165,122 neurons",
  phase: "", caption: "From connectome to readout", small: "paired trial: 150-neuron demo network", source: "MaleCNS v1.0 (Berg et al. 2025) · transmitter predictions (Eckstein et al. 2024)",
  controls: [["looming_threat", "Looming"], ["vinegar", "Vinegar"], ["female_fly", "Courtship"]],
  transport: {min: -0.25, max: 0.75, dur: 6, mark: 0, markLabel: "0 s · Onset", ph: ["Baseline", "Stimulus"], fmt: t => (t < -.005 ? "−" : t > .005 ? "+" : "") + Math.abs(t).toFixed(2) + " s", t0: "−0.25 s", t1: "+0.75 s"},
  scene(s, t) {
    const steps0 = 0; const steps = [["MaleCNS", "165,122 neurons"], ["Wiring", "native or rung 1–5"], ["Lesion", "A · B · controls"], ["LIF sim", "stimulus vs blank"], ["Readout", "Δ rate + guard"], ["Statistics", "rank · Holm"]];
    const prog = (t + .25), active = Math.min(5, Math.floor(prog * 6));
    let b = steps.map(([a, d], i) => { const x = 22 + i * 116, on = i <= active;
      return `<rect x="${x}" y="22" width="104" height="68" rx="12" fill="${on ? "#173535" : "#101923"}" stroke="${on ? C.mint : "#283441"}"/><text x="${x + 52}" y="50" text-anchor="middle" class="big" style="font-size:13px">${a}</text><text x="${x + 52}" y="70" text-anchor="middle">${d}</text>` + (i < 5 ? `<text x="${x + 110}" y="60" text-anchor="middle" style="fill:${C.mint}">›</text>` : ""); }).join("");
    const data = conditions.tasks[s.ctrl], bl = data.blank, st = data.stimulus, before = conditions.onset_ms / conditions.bin_ms;
    const all = [...bl, ...st], lo = Math.floor(Math.min(...all) - 1), hi = Math.ceil(Math.max(...all) + 1);
    const x = i => 60 + 630 * i / bl.length, y = lin(lo, hi, 396, 140), path = v => v.map((val, i) => (i ? "V" : "M" + x(0) + " ") + y(val) + "H" + x(i + 1)).join("");
    b += `<text x="60" y="124" class="big">Paired trial: same seed, with and without the stimulus</text>`;
    b += `<rect x="${x(before)}" y="136" width="${x(bl.length) - x(before)}" height="262" fill="${C.orange}" opacity=".05"/>` + grid(y, [lo, Math.round((lo + hi) / 2), hi], 60, 690);
    b += `<path d="M${x(before)} 134V398" stroke="${C.orange}" stroke-dasharray="4 3"/><path d="${path(st)}" stroke="${C.violet}" fill="none" stroke-width="2.6"/><path d="${path(bl)}" stroke="${C.mint}" fill="none" stroke-width="2.4" stroke-dasharray="5 2"/>`;
    const px = 60 + 630 * (t + .25), bi = Math.max(0, Math.min(bl.length - 1, Math.floor((t + .25) / .05)));
    b += `<path d="M${px} 134V398" stroke="#fff" opacity=".75"/><text x="690" y="420" text-anchor="end" class="val">blank ${bl[bi].toFixed(2)} Hz · stimulus ${st[bi].toFixed(2)} Hz</text><text x="60" y="420">Hz, 50 ms bins, 100 paired trials</text>`;
    return svg(720, 480, b, "Simulation pipeline and paired trial");
  },
  tabs: [["connectome", "Connectome", () => readouts([["neurons", "165,122"], ["connections", "6,206,071"], ["min synapses", "5"]]) +
      `<p>Weights are synapse counts. Signs come from each neuron's <b>predicted transmitter</b>: a network classifies synapse EM images (Eckstein et al. 2024; ~94% accurate per neuron). Our mapping:</p><table class="sv"><tr><th>Transmitter</th><th class="r">Neurons</th><th class="r">Sign</th></tr>${R.validation.signs.map(s => `<tr><td>${s.transmitter}</td><td class="r">${s.n.toLocaleString("en-US")}</td><td class="r">${s.sign}</td></tr>`).join("")}</table><p class="small">Dopamine, octopamine and serotonin as +1 is our simplification; in flies they act as modulators.</p>`],
    ["neuron", "Neuron model", () => `<div class="formula">τ_m dV/dt = −(V − V_rest) + I_syn + I_bg + I_stim + σξ<br>τ_s dI_syn/dt = −I_syn + w Σ sign_j · W_ij · spikes_j</div><table class="sv">${[["τ_m / τ_s", "20 ms / 5 ms"], ["threshold / reset", "−45 / −52 mV"], ["refractory", "2 ms"], ["time step / trial", "0.5 ms / 1 s"], ["background", "Poisson 25 Hz, amplitude 4.5"], ["score", "readout rate, last 750 ms, stimulus − blank"]].map(([a, b]) => `<tr><td>${a}</td><td class="r">${b}</td></tr>`).join("")}</table><p class="small">Same model class as the FlyWire whole-brain LIF of Shiu et al. 2024.</p>`],
    ["calib", "Calibration & guard", () => `<h3>Drive calibration</h3><p>Stimulus strength is set on the intact graph from the <b>driven input population only</b> (smallest gain reaching ≥ 40 Hz), never from the readout — so it cannot favour the native wiring.</p>${readouts([["LPLC2", "56 Hz"], ["vinegar ORNs", "77 Hz"], ["LC10a", "60 Hz"]])}<h3>Activity guard</h3><ul class="checks"><li class="ok">Whole-brain rate within 0.25–2.5× native</li><li class="ok">≥ 1% of neurons active; mean below 200 Hz</li><li class="ok">Every region of ≥ 200 cells within 0.25–2.5× (pre-registered floor)</li><li class="bad">Failed shuffles count against the native brain</li></ul>`],
    ["accuracy", "Accuracy", () => `${verdictBar()}<ul class="checks"><li class="ok">Routing is right: transmitters, labelled lines, LPLC2/LC4 → giant fibre, KC → MBON excitation.</li><li class="bad">Dynamics are not: the giant fibre fires a train instead of one spike; the mushroom body fires ~100× too fast at rest; DPM's transmitter is mis-predicted.</li><li class="ok">Local re-runs reproduce the cluster: DNp01 13.7 vs 14.6 Hz; MBON 6.77 vs 6.66 Hz.</li></ul><p class="small">Details: “Sources vs model”.</p>`]],
  methods: `<h3>Connectome</h3><p>MaleCNS v1.0: whole male brain and nerve cord from electron microscopy. Connections with fewer than 5 synapses are removed; weight = synapse count; sign = sign of the presynaptic neuron's predicted transmitter.</p><h3>Paired trials</h3><p>Each simulation runs twice with the same seed: once with the stimulus (from 250 ms) and once blank. The score is the readout's rate difference over the last 750 ms. The chart here replays the 150-neuron demo network; MaleCNS runs use the same protocol.</p><h3>Tasks</h3><p>Looming: LPLC2 ramp → giant fibre (DNp01, 2 cells). Vinegar: DM1/VA2/vinegar ORNs → γ KCs + MBONs (1,654 cells). Courtship: LC10a + pC1 → DNa02/pIP10 (4 cells; descriptive, 0.17 Hz).</p>`,
};

V.statistics = {
  title: "Statistical approach & experiment design", sub: "Rank the native brain among shuffles, correct across rungs, and test native lesions by sign-flip", panel: "Statistics", tag: "α = 0.05",
  phase: "", caption: "H1 null, confirmatory run A", small: "play: shuffles arrive one by one",
  source: "Besag & Clifford 1989 · Holm 1979 · Clopper & Pearson 1934",
  controls: [["rung5_spatial_swap", "Rung 5"], ["rung4_region_swap", "Rung 4"], ["rung3_degree_strength_swap", "Rung 3"]],
  transport: {min: 0, max: 5000, dur: 12, mark: null, ph: ["", ""], fmt: t => Math.round(t).toLocaleString("en-US") + " draws", t0: "0 draws", t1: "5,000 draws"},
  prep(s) { s.order = drawOrder(s.ctrl); }, playTab: "rank",
  scene(s, t) {
    const {h, draws} = s.order, n = Math.round(t), counts = h.counts.map(() => 0); let k = 0;
    for (let i = 0; i < n; i++) { counts[draws[i].bin]++; if (draws[i].exceed) k++; }
    s.live = {n, k};
    const lo = h.edges[0], hi = Math.max(h.edges.at(-1), h.native * 1.05), x = lin(lo, hi, 60, 690), maxC = Math.max(...h.counts);
    const y = v => v <= 0 ? 392 : 392 - Math.log10(v + 1) / Math.log10(maxC + 1) * 236;
    let b = stepHist(h, x, y, "#2a3845", .25) + stepHist(h, x, y, RC[s.ctrl], .55, counts);
    b += `<path d="M${x(h.native)} 140V392" stroke="${C.native}" stroke-width="2.6"/><text x="${x(h.native) - 6}" y="152" text-anchor="end" class="val" style="fill:${C.native}">native ${num(h.native, 2)} Hz</text>`;
    b += [lo, (lo + hi) / 2, hi].map(v => `<text x="${x(v)}" y="408" text-anchor="middle">${num(v, 1)}</text>`).join("") + `<text x="375" y="426" text-anchor="middle">H1 score of shuffled graph (Hz) · log counts</text>`;
    const p = (1 + k) / (n + 1);
    b += `<text x="60" y="64" class="lbl">shuffles B</text><text x="60" y="102" class="hero" style="fill:${C.mint}">${n.toLocaleString("en-US")}</text>
      <text x="260" y="64" class="lbl">k ≥ native</text><text x="260" y="102" class="hero" style="fill:${C.native}">${k}</text>
      <text x="430" y="64" class="lbl">p = (1 + k) / (B + 1)</text><text x="430" y="102" class="hero" style="fill:${C.violet}">${n ? p.toFixed(4) : "–"}</text>`;
    return svg(720, 480, b, "Monte Carlo null accumulating");
  },
  tabs: [["rank", "Rank test", s => { const r = mc("confirm-h1", "H1 response", s.ctrl), n = s.live ? s.live.n : 0, k = s.live ? s.live.k : 0;
      return `<div class="formula">k = #{shuffles ≥ native} + #{invalid shuffles}<br>p = (1 + k) / (B + 1)</div>${readouts([["now: B", n.toLocaleString("en-US")], ["now: k", k, C.native], ["final π", pct(r.pi)], ["final Holm p", r.holm, C.violet]])}<p>Invalid shuffles count <em>against</em> the native brain, so the test is conservative. With every shuffle drawn from one Besag–Clifford hub, the p-value is exact under the null.</p>`; }],
    ["holm", "Holm", () => `<div class="chart">${holmChart()}</div><p>Holm's step-down procedure: sort the five p-values; the smallest must beat 0.05/5, the next 0.05/4, and so on. Rungs 1–2 always give p = 1, so the informative rungs face 1%, 1.25% and 1.67%.</p>`],
    ["lesion", "Lesion test", () => `<div class="formula">DDI = [d′(A,vin) − d′(A,loom)] + [d′(B,loom) − d′(B,vin)]<br>d′(L,T) = deficit(L,T) − deficit(L_ctrl,T)</div><p>Native: exact one-sided sign-flip test on per-seed DDIs (10,000 flips). A <b>double</b> dissociation also needs both lesions to impair their own task (crossover). Against shuffles: one DDI per graph enters the same rank test.</p>${readouts([["DDI (32 seeds)", num(R.native.summary.ddi.mean, 1) + " Hz", C.native], ["95% CI", `${num(R.native.summary.ddi.lo, 1)}–${num(R.native.summary.ddi.hi, 1)}`], ["p", "10⁻⁴"]])}`],
    ["cal", "Calibration", () => `<div class="chart">${calChart()}</div><p>500 structureless graphs where H₀ holds by construction, each ranked among 19 draws. Ranks are uniform (dashed line = expected) and false positives 3.8–6.8% at nominal 5%.</p>`],
    ["power", "Power", () => `<div class="chart">${powerChart()}</div><p>Holm power vs shuffles per rung at the confirmatory π. Above its cut-off, more draws make significance <em>less</em> likely — only tests with π below the cut-off gain power.</p>`],
    ["design", "Design", () => `<table class="sv"><tr><th>Run</th><th>Seed</th><th class="r">Draws</th><th class="r">Seeds</th><th>Role</th></tr>${[["100 draws", "0", "100", "2", "first full design"], ["1,000 draws", "0", "1,000", "2", "lower p floor"], ["Native 12", "0", "–", "12", "native lesions"], ["Confirm. A", "20261213", "5,000", "2", "H1 + separability", 1], ["Confirm. B", "20261213", "1,000", "4", "lesion DDI", 1], ["Confirm. C", "20261213", "–", "32", "native lesions", 1]].map(r => `<tr class="${r[5] ? "hl" : ""}"><td>${r[0]}</td><td>${r[1]}</td><td class="r">${r[2]}</td><td class="r">${r[3]}</td><td>${r[4]}</td></tr>`).join("")}</table><ol class="steps"><li>Pilot → input-only drive calibration</li><li>100 draws: blocked by guard and calibration issues</li><li>Pre-registration 1 → re-analysis, 1,000 draws</li><li>Power & CI study of every test</li><li>Pre-registration 2 → confirmatory rerun (fresh seed)</li></ol>`]],
  methods: `<h3>Exactness</h3><p>Besag–Clifford: one swap chain runs from the native graph to a hub; each shuffle runs forward from the hub. Under H₀ the native graph and the shuffles are exchangeable, so the add-one rank p-value is exact.</p><h3>Effect sizes</h3><p>π with a Clopper–Pearson interval, raw difference and Glass's Δ with bootstrap CIs.</p><h3>Power</h3><p>Simulated by drawing k ~ Binomial(B, π) for all rungs jointly and applying Holm; assurance averages over a Jeffreys posterior for π.</p>`,
};

V.shuffling = {
  title: "Shuffling method — and why it is valid", sub: "Five nested nulls, each keeping more of the real wiring fixed", panel: "Shuffling", tag: "Besag–Clifford",
  phase: "Shuffling", caption: "Toy network: 12 neurons, 3 regions", small: "orange = moved · white = moving now",
  source: "Maslov & Sneppen 2002 (degree-preserving swaps) · Besag & Clifford 1989",
  controls: [["rung1", "Rung 1"], ["rung2", "Rung 2"], ["rung3", "Rung 3"], ["rung4", "Rung 4"], ["rung5", "Rung 5"]], ctrlDefault: "rung3",
  transport: {min: 0, max: 12, dur: 9, mark: null, ph: ["", ""], fmt: t => "move " + Math.floor(t), t0: "native", t1: "shuffled"},
  prep(s) { s.states = swapSequence(s.ctrl); V.shuffling.transport.max = s.states.length - 1; }, playTab: "keeps",
  scene(s, t) { const step = Math.floor(t), st = s.states[Math.min(step, s.states.length - 1)]; s.inv = invariants(st.E); s.step = step; return toyScene(s.states, step); },
  tabs: [["keeps", "What it keeps", s => { const K = {rung1: 1, rung2: 2, rung3: 4, rung4: 5, rung5: 6, native: 7}, cols = ["Edges & weights", "E/I budget", "Degree", "Strength", "Region pairs", "Local ≤ R", "Partners"];
      const rows = [["rung1", "Rung 1 · full"], ["rung2", "Rung 2 · sign"], ["rung3", "Rung 3 · degree"], ["rung4", "Rung 4 · region"], ["rung5", "Rung 5 · spatial"], ["native", "Native"]];
      const inv = s.inv || {}, ok = v => v ? `<b style="color:${C.good}">✓</b>` : `<b style="color:${C.bad}">✕</b>`;
      return `<table class="matrix"><tr><th></th>${cols.map(c => `<th>${c}</th>`).join("")}</tr>${rows.map(([k, l]) => `<tr class="${k === s.ctrl ? "sel" : ""}"><th class="rowh">${l}</th>${cols.map((_, j) => `<td class="${j < K[k] ? "on" : ""}">${j < K[k] ? "✓" : "–"}</td>`).join("")}</tr>`).join("")}</table>
        <h3>Live check on the toy network</h3>${readouts([["moves done", s.step ?? 0], ["E/I budget", ok(inv.ei)], ["degree & strength", ok(inv.strength)], ["region pairs", ok(inv.regions)]])}
        <p class="small">Rungs 3–5 swap the targets of two equal-weight edges (a→b, c→d ⇒ a→d, c→b): every in/out degree and strength stays exactly the same. Rung 4 swaps within a region pair; rung 5 also requires both new edges ≤ 160 µm.</p>`; }],
    ["valid", "Why it is valid", () => `<ul class="checks"><li class="ok"><b>Exact p-values</b> — Besag–Clifford sampling makes native and shuffles exchangeable under H₀; the chain need not mix.</li><li class="ok"><b>Detailed balance</b> — a unit test confirms the rung 3–5 swap kernels are symmetric.</li><li class="ok"><b>Known-null calibration</b> — uniform ranks and 3.8–6.8% false positives at nominal 5%.</li><li class="ok"><b>Invariants logged</b> for every draw; every graph fingerprinted (SHA-256).</li><li class="ok"><b>Stable dynamics</b> — rungs 3–5 stay in the native activity regime (0–3 guard failures in 30,000).</li><li class="bad"><b>Caveat: one hub per run</b> — conclusions can differ between seeds (see “Hub effect”). Fix: multi-hub designs.</li></ul>`],
    ["hub", "Hub effect", () => `<div class="chart">${hubChart("rung5_spatial_swap")}</div><p>Same test (lesion DDI vs rung 5), two hubs: the shuffle mean moved from −3.1 to +3.6 Hz, turning 0/1,000 exceedances into 58/1,000. Each test is valid for its own hub, but more draws cannot remove hub-to-hub variation.</p>`]],
  methods: `<h3>Rung 1 — full shuffle</h3><p>Keeps edge count and the weight multiset; every weight placed at a random position.</p><h3>Rung 2 — sign shuffle</h3><p>As rung 1 within each presynaptic sign class: the E/I synapse budgets are fixed.</p><h3>Rung 3 — degree/strength swap</h3><p>Equal-weight target swaps keep every neuron's in/out degree and strength.</p><h3>Rung 4 — region swap</h3><p>Swaps only within the same (source region, target region) bucket.</p><h3>Rung 5 — spatial swap</h3><p>Additionally both new edges must be ≤ R = 160 µm (median same-superclass soma distance). Budget: max(100, 10|E|) swap attempts per draw.</p>`,
};

V.validation = {
  title: "Sources and comparison with our results", sub: "27 checks of the simulated brain against published experiments", panel: "Comparison", tag: "27 checks",
  phase: "", caption: "Agreement per comparison", small: "click a tile",
  source: "Primary literature (text, figure legends or abstracts) · Aragon et al. 2022 recordings, CC BY 4.0",
  transport: {min: -0.882353, max: 0.8823529, dur: 8, mark: 0, markLabel: "0 s · Odour onset", ph: ["Control air", "Apple cider vinegar"], fmt: t => (t < -.005 ? "−" : t > .005 ? "+" : "") + Math.abs(t).toFixed(2) + " s", t0: "−0.88 s", t1: "+0.88 s"},
  state: {sel: 3}, playTab: "trace",
  scene(s) {
    const paths = [...new Set(R.validation.lit.map(r => r.pathway))], colW = 720 / paths.length, most = Math.max(...paths.map(p => R.validation.lit.filter(r => r.pathway === p).length)), step = Math.min(44, 352 / most), th = step - 6;
    const col = {agrees: C.good, partial: C.warn, disagrees: C.bad, "n/c": "#56616d"};
    let b = "";
    paths.forEach((p, j) => {
      b += `<text x="${j * colW + colW / 2}" y="52" text-anchor="middle" class="lbl" style="font-size:12px;font-weight:600">${p}</text>`;
      R.validation.lit.map((r, i) => [r, i]).filter(([r]) => r.pathway === p).forEach(([r, i], k) => {
        const x = j * colW + 6, y = 64 + k * step, sel = i === s.sel;
        b += `<g data-click="${i}"><rect x="${x}" y="${y}" width="${colW - 12}" height="${th}" rx="8" fill="${col[r.verdict]}" opacity="${sel ? 1 : .78}" stroke="${sel ? "#fff" : "none"}" stroke-width="2" data-tip="${esc(r.comparison)} — ${r.verdict}"/>
          <text x="${x + (colW - 12) / 2}" y="${y + th / 2 + 4}" text-anchor="middle" style="fill:#07171a;font:600 10.5px -apple-system,sans-serif">${esc(r.comparison.length > 14 ? r.comparison.slice(0, 13) + "…" : r.comparison)}</text></g>`;
      });
    });
    return svg(720, 480, b, "Scorecard of 27 comparisons");
  },
  click(s, i) { s.sel = +i; },
  tabs: [["detail", "Selected", s => { const r = R.validation.lit[s.sel], cls = {agrees: "agrees", partial: "partial", disagrees: "disagrees", "n/c": "nc"}[r.verdict];
      return `<div class="detail"><div><span class="chip ${cls}">${r.verdict === "n/c" ? "not comparable" : r.verdict}</span> <span class="small">${esc(r.pathway)}</span></div><p><b>${esc(r.comparison)}</b></p><p class="pub">${esc(r.published)}</p><p class="mod">${esc(r.model)}</p></div>${verdictBar()}<p class="small">Routing (which cells drive which) is fly-like; dynamics and the mushroom-body firing regime are not.</p>`; }],
    ["regime", "Firing regime", () => `<div class="chart">${regimeChart()}</div><p class="small">Spontaneous rates (log). Green: published ranges (ORNs 1–30 Hz, KCs 0.1 ± 0.4 Hz, PNs 4.6 ± 4.2 Hz). Red bars exceed 100 Hz.</p>`],
    ["matched", "Matched", () => readouts([["GF spikes / loom: model", num(R.validation.gf_spikes, 1), C.violet], ["flies", "0–2", C.good], ["γKC responding: model", pct(R.validation.kc_any, 0), C.violet], ["flies", "6 ± 5%", C.good], ["γKC at rest: model", "36 Hz", C.violet], ["flies", "0.1 Hz", C.good], ["MBON11 odour: model", "0 Hz", C.violet], ["flies", "≈80 Hz", C.good]]) + `<p class="small">Sources: von Reyn 2014; Turner 2008; Hige 2015.</p>`],
    ["trace", "γ KC trace", (s, t) => { const tc = traceChart(t); return `<div class="sv-legend"><span>${dot(C.bad)}flies (mean of 3) <b>${num(tc.fly, 2)}</b></span><span>${dot(C.violet)}MaleCNS model <b>${num(tc.model, 2)}</b></span></div><div class="chart">${tc.svg}</div><p class="small">Baseline-subtracted, max-normalised. Permutation p = ${R.appendix.permutation_p}; shape r = ${R.appendix.shape_r}. Press play to scrub like the Fly recordings view.</p>`; }],
    ["paradox", "KC paradox", () => `<div class="chart">${mechChart()}</div><ul class="checks"><li class="ok">Cutting only KC→MBON synapses lowers the response, as in flies.</li><li class="bad">The rise comes from KCs' other outputs, through DPM.</li><li class="ok">DPM made inhibitory (GABA/serotonin; Haynes 2015, Lee 2011) → lesion lowers the response by 74%.</li></ul><p class="small">MaleCNS predicts DPM as dopaminergic, so the model made it excitatory — the “disinhibition” is a model artefact.</p>`]],
  methods: `<h3>How comparisons were graded</h3><p>Published values were taken from the text, figure legends or abstracts of primary papers. Matched observables were used where possible (spikes per trial, share of cells responding, spontaneous rates); otherwise sign, necessity and selectivity. Grades: agrees, partially agrees, disagrees, not comparable.</p><h3>New local simulations</h3><p>8 seeds per condition with the calibrated drives reproduce the cluster runs (DNp01 13.7 vs 14.6 Hz; MBON 6.77 vs 6.66 Hz) and explain the disagreements (DPM sign, rate saturation, inhibitory input onto DNa02).</p>`,
};

V.results = {
  title: "Results", sub: "Confirmatory nulls, every test across runs, and native lesions", panel: "Results", tag: "confirmatory",
  phase: "", caption: "Null distributions by rung", small: "log counts · red line = native",
  source: "Confirmatory runs A–C (seed 20261213) · outputs/power-study",
  controls: [["H1", "H1 response"], ["separability", "Separability"], ["ddi", "Lesion DDI"]],
  scene(s) {
    let b = "";
    const rows = s.ctrl === "ddi" ? ["rung4_region_swap", "rung5_spatial_swap"] : RUNGS;
    rows.forEach((r, i) => {
      const y0 = 16 + i * (420 / rows.length), hgt = 420 / rows.length - 30;
      let hs, nat, row, lo, hi;
      if (s.ctrl === "ddi") { const hubs = Object.values(R.hists.ddi_hubs); hs = hubs; lo = -25; hi = 35; row = mc("confirm-lesion", "lesion DDI", r); nat = 14.12; }
      else { const h = R.hists[s.ctrl][r]; hs = [h]; lo = h.edges[0]; hi = Math.max(h.edges.at(-1), h.native * 1.04); nat = h.native; row = mc("confirm-h1", s.ctrl === "H1" ? "H1 response" : "NMF separability", r); }
      const x = lin(lo, hi, 60, 690), maxC = Math.max(...hs.flatMap(h => (s.ctrl === "ddi" ? h[r] : h).counts)), y = v => v <= 0 ? y0 + hgt : y0 + hgt - Math.log10(v + 1) / Math.log10(maxC + 1) * (hgt - 14);
      hs.forEach((h, k) => { const hh = s.ctrl === "ddi" ? h[r] : h; b += stepHist(hh, x, y, s.ctrl === "ddi" && k === 0 ? "#9aa5b1" : RC[r], s.ctrl === "ddi" ? .3 : .5); });
      b += `<path d="M${x(nat)} ${y0}V${y0 + hgt}" stroke="${C.native}" stroke-width="2.4"/><text x="60" y="${y0 + 12}" class="big" style="fill:${RC[r]}">${RN[r]}</text>
        <text x="690" y="${y0 + 12}" text-anchor="end" class="val">π = ${pct(row.pi)} · Holm p ${row.holm} · ${row.relevant ? "significant & relevant" : row.reject ? "significant" : "not significant"}</text>
        ${[lo, (lo + hi) / 2, hi].map(v => `<text x="${x(v)}" y="${y0 + hgt + 14}" text-anchor="middle">${num(v, s.ctrl === "separability" ? 2 : 1)}</text>`).join("")}`;
    });
    if (s.ctrl === "ddi") b += `<text x="690" y="446" text-anchor="end">grey: hub 1 (seed 0) · orange/green: hub 2 (confirmatory B)</text>`;
    return svg(720, 480, b, "Null distributions");
  },
  tabs: [["forest", "All tests", s => `<div class="chart">${forest(s.ctrl === "H1" ? "H1 response" : s.ctrl === "separability" ? "NMF separability" : "lesion DDI")}</div><p class="small">π with 95% CI for every run. Filled: Holm-significant. Green band: relevance region (upper CI ≤ 1%).</p>`],
    ["native", "Native lesions", () => `<div class="chart">${nativeChart()}</div><p>DDI = ${num(R.native.summary.ddi.mean, 1)} Hz [${num(R.native.summary.ddi.lo, 1)}, ${num(R.native.summary.ddi.hi, 1)}], p = 10⁻⁴. Lesion B removes looming; lesion A raises vinegar (a model artefact, see Sources vs model). Crossover false → <b>single dissociation</b>.</p>`],
    ["summary", "Summary", () => `${summaryMatrix()}<ul class="checks"><li class="ok">Specific partners carry the sensory response (beats every rung-5 shuffle).</li><li class="ok">Task separability is mesoscale (beats only degree-preserving shuffles).</li><li class="ok">Native lesions: robust single dissociation.</li><li class="bad">Lesion pattern not shown to be wiring-specific (hub-dependent).</li></ul>`],
    ["seeds", "Seeds", () => `<div class="chart">${seedChart()}</div><p>The native DDI estimate moved from 20.9 Hz (2 seeds) to 14.1 Hz (32 seeds): seed noise is small next to graph-to-graph variation for the shuffle tests, but matters for the native estimate. The sign-flip test needs ≥ 5 seeds to reach p &lt; 0.05.</p>`]],
  methods: `<h3>What replicated</h3><p>H1 at rung 5 (0/5,000; Glass's Δ = 41.5), separability at rung 3 (π = 0.10%), and the native single dissociation (32 seeds).</p><h3>What did not</h3><p>H1 at rung 4 (π 1.9%) and the lesion DDI at rung 5 (π 5.8% on the new hub vs 0% on the old), because all shuffles of a run share one Besag–Clifford hub.</p>`,
};

V.rl = {
  title: "Reinforcement learning (extra)", sub: "Keep every native synapse and sign; learn only weights — and compare with shuffles and random weight changes", panel: "RL", tag: "v2 pilot",
  phase: "NES training", caption: "v2 pilot training on MaleCNS", small: "violet: policy mean · grey: untuned base · orange: best candidate",
  source: "scripts/rl_base_weights.py · rl_vs_shuffle.py · outputs/rl_base",
  transport: {min: 1, max: 15, dur: 10, mark: null, ph: ["", ""], fmt: t => "iteration " + Math.floor(t), t0: "iteration 1", t1: "iteration 15"},
  scene(s, t) { const r = rlScene(t); s.at = r.at; return r.svg; }, playTab: "train",
  tabs: [["train", "Training", s => { const a = s.at || (k => R.rl.history[0][k]);
      return `${readouts([["reward (policy)", num(a("mean"), 2), C.violet], ["reward (base)", num(a("base"), 2), "#8a99a8"], ["looming ÷ base", num(a("loom"), 2) + "×", C.native], ["vinegar ÷ base", num(a("vin"), 2) + "×", C.mint], ["female fly", num(a("fem"), 1) + " Hz", C.orange]])}<p>15 iterations of natural evolution strategies (62 candidates each); all 930 candidate evaluations passed the activity check. The policy reaches the looming and vinegar bands (1–1.5×) and lifts the female-fly response into its 3–10 Hz band.</p>`; }],
    ["policy", "Policy & reward", () => `<h3>Policy</h3><div class="formula">W′_ij = 2^θ_b(i,j) · W_ij,  θ ∈ [−1, 1]  (gain ×0.5 … ×2)</div><p>46 labelled groups; a block is all synapses from one group to another; 380 trainable blocks cover 100% of synapses. θ = 0 is the native brain.</p><h3>Reward (v2)</h3><div class="formula">R = softmin_τ=0.5(band credit) − 0.5·cross-talk − 2.0·do-no-harm<br>credit = 1 − min(log₂ distance to band, 4)</div><p class="small">Bands: looming and vinegar 1–1.5× native; female fly 3–10 Hz. Do-no-harm penalises blank-trial changes in uninvolved groups.</p>`],
    ["did", "What we did", () => `<ol class="steps"><li><b>v1 generalist</b>: one gain vector for three tasks; 4 of 5 generalisation criteria; over-drove looming ×10.9.</li><li><b>v2 pilot</b>: band reward, cross-talk and do-no-harm; ablations traced side effects to antennal-lobe and central-brain blocks.</li><li><b>random &lt; native &lt; RL</b>: RL brain measured exactly like the shuffle experiment (32 seeds).</li><li><b>Rank test vs random weights</b>: RL among 199 random weight changes of the same size.</li></ol>`],
    ["scale", "Performance", () => `<div class="chart">${scaleChart("overall")}</div><p class="small">Share of the target reached (overall). Order: rungs 1–2 &lt; rung 3 &lt; rung 4 &lt; rung 5 &lt; random weights &lt; native &lt; RL.</p>`],
    ["random", "vs random", () => `<table class="sv"><tr><th>Task</th><th class="r">Native</th><th class="r">RL</th><th class="r">Δ</th><th class="r">Random ≥ RL</th><th class="r">Holm</th></tr>${R.rl.vs.map(r => `<tr><td>${esc(r.task.replace("_threat", "").replace("_", " "))}</td><td class="r">${r.native == null ? "–" : num(r.native, 2)}</td><td class="r">${r.rl == null ? "–" : num(r.rl, 2)}</td><td class="r">${r.diff == null ? "–" : (r.diff >= 0 ? "+" : "") + num(r.diff, 2)}</td><td class="r">${pct(r.pi_random, 1)}</td><td class="r" style="color:${r.holm_random <= .05 ? C.good : "#98aabc"}">${num(r.holm_random, 3)}</td></tr>`).join("")}</table><p>RL beats native on every task (paired, 32 seeds). Against same-size random weight changes it wins only on <b>female fly</b> and <b>overall efficiency</b>.</p>`],
    ["untrained", "Untrained", () => `<div class="chart">${untrainedChart()}</div><p class="small">Response ÷ native. Shuffles over-drive untrained pathways; RL suppresses CO₂ avoidance and backward walking.</p>`]],
  methods: `<h3>Learner</h3><p>Antithetic natural evolution strategies with Adam and common random numbers; σ 0.2→0.05, learning rate 0.03→0.01 (cosine), 2 seeds and 2 stratified drives per task.</p><h3>Splits</h3><p>Training drives ×0.8–1.2 on fresh seeds; validation ×0.7/×1.3 plus LC4 escape and backward walk; test on 8 held-out seeds with CO₂ avoidance, courtship song and the dopamine tasks unseen.</p><h3>Comparison</h3><p>Native was ranked among random wirings; RL is ranked among 199 random weightings of the native wiring of the same size (Holm over looming, vinegar, female fly and overall efficiency).</p>`,
};

V.future = {
  title: "Future work & appendix", sub: "Next steps, glossary, reproduction and sources", panel: "Appendix", tag: "reference",
  phase: "", caption: "Future work", small: "", source: "github.com/ani7101/Connectome-male-cns · branch results/malecns-2026-12",
  scene() {
    let b = "";
    FUT.forEach(([t, d], i) => { const x = 24 + (i % 2) * 344, y = 24 + Math.floor(i / 2) * 130;
      b += `<rect x="${x}" y="${y}" width="328" height="118" rx="14" fill="#101923" stroke="#283441"/><rect x="${x}" y="${y}" width="5" height="118" rx="2" fill="${C.mint}"/><text x="${x + 18}" y="${y + 28}" class="big">${esc(t)}</text>`;
      const words = d.split(" "); let line = "", ly = y + 52;
      for (const w of words) { if ((line + w).length > 44) { b += `<text x="${x + 18}" y="${ly}" class="lbl" style="font-size:12.5px">${esc(line)}</text>`; line = ""; ly += 18; } line += w + " "; }
      b += `<text x="${x + 18}" y="${ly}" class="lbl" style="font-size:12.5px">${esc(line)}</text>`; });
    return svg(720, 480, b, "Future work");
  },
  tabs: [["gloss", "Glossary", () => `<dl class="gloss">${[["Rung", "One randomization null of the ladder"], ["Shuffle / draw", "One randomized graph from a rung"], ["Hub", "Graph from which all Besag–Clifford draws of a rung start"], ["π", "Share of shuffles ≥ native"], ["Holm", "Step-down family-wise error control"], ["Relevant", "Significant and upper CI of π ≤ 1%"], ["Glass's Δ", "(native − shuffle mean) / shuffle SD"], ["DDI", "Double-dissociation index"], ["Crossover", "Both lesions impair their own task"], ["Activity guard", "Network stays in the native activity regime"], ["Model artefact", "Result caused by a model flaw, not fly biology"]].map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("")}</dl>`],
    ["repro", "Reproduce", () => `<p>Everything needed to re-run — code, MaleCNS inputs (Git LFS), calibration, batch job scripts, result tables, RL models and the LaTeX report — is on branch <b>results/malecns-2026-12</b> of <b>ani7101/Connectome-male-cns</b>. See REPRODUCE.md.</p><div class="formula">python3 scripts/export_results_site.py<br># rebuilds results-data.js for this site</div>`],
    ["numbers", "Key numbers", () => `<table class="sv">${[["Neurons / connections", "165,122 / 6,206,071"], ["Spectral radius (native vs random)", `${R.facts.spectral_radius.toLocaleString("en-US")} vs ${R.facts.er_spectral_radius}`], ["NMF (run A)", `k = ${R.facts.nmf_k}, ${pct(R.facts.nmf_explained, 0)} explained`], ["Native DDI, 32 seeds", `${num(R.native.summary.ddi.mean, 2)} Hz`], ["H1 rung 5", "0/5,000, Glass's Δ 41.5"], ["Separability rung 3", "π = 0.10%"], ["RL − native, task performance", `+${R.rl.p_rl_native.P} [${R.rl.p_rl_native.P_lo}, ${R.rl.p_rl_native.P_hi}]`]].map(([a, b]) => `<tr><td>${a}</td><td class="r">${b}</td></tr>`).join("")}</table>`],
    ["sources", "Sources", () => `<ul class="checks">${["Berg et al. 2025 — MaleCNS connectome", "Eckstein et al. 2024 Cell — transmitter prediction", "Shiu et al. 2024 Nature — whole-brain LIF", "Besag & Clifford 1989 — exact Monte Carlo tests", "Klapoetke 2017; Ache 2019; von Reyn 2014; Dombrovski 2023; Gaitanidis 2025 — looming", "Aso 2014; Li 2020; Turner 2008; Barnstedt 2016; Hige 2015; Lin 2014 — mushroom body", "Haynes 2015; Lee 2011 — DPM transmitters", "Aragon et al. 2022 eLife — γ KC recordings (CC BY 4.0)"].map(s => `<li class="ok">${s}</li>`).join("")}</ul>`],
    ["cite", "Citation", () => `<pre class="bib">@misc{malecns_wiring_2026,
  title  = {Does the wiring matter? Constrained randomization,
            lesions and reinforcement learning on the complete
            male Drosophila connectome},
  author = {[Author names]},
  year   = {2026},
  note   = {github.com/ani7101/Connectome-male-cns,
            branch results/malecns-2026-12}
}</pre>`]],
  methods: `<h3>Reading this site</h3><p>“Live demo” is the original FlyScope replay. The other tabs summarise the MaleCNS shuffle, lesion and RL experiments; every number is generated from the stored result tables. The full report (LaTeX/PDF) contains the methods, tables and references.</p>`,
};

// ------------------------------------------------------------------------------- controller
let cur = null, t = 0, playing = false, prev = 0, frame = 0;
const S = {};
function setView(name) {
  for (const b of g("sections").children) b.setAttribute("aria-pressed", b.dataset.view === name);
  const demo = name === "demo";
  g("demoView").hidden = !demo; g("sectionView").hidden = demo; document.body.classList.toggle("insection", !demo);
  if (demo) { stop(); cur = null; document.title = "FlyScope · " + document.querySelector("#demoView h1").textContent; return; }
  if (typeof setPlaying === "function") setPlaying(false);
  cur = name; const v = V[name], s = S[name] || (S[name] = {...(v.state || {}), tab: v.tabs[0][0], ctrl: v.controls ? (v.ctrlDefault || v.controls[0][0]) : null});
  document.title = "FlyScope · " + v.title;
  g("svTitle").textContent = v.title; g("svSub").textContent = v.sub;
  g("svPanelTitle").textContent = v.panel; g("svPanelTag").textContent = v.tag || "";
  g("svCaption").textContent = v.caption; g("svSmall").textContent = v.small || "";
  g("svPhase").querySelector("span").textContent = v.phase || ""; g("svPhase").hidden = !v.phase;
  g("svSource").textContent = v.source || "";
  const box = g("svControls"); box.replaceChildren();
  (v.controls || []).forEach(([k, l]) => { const b = document.createElement("button"); b.textContent = l; b.dataset.k = k; b.setAttribute("aria-pressed", k === s.ctrl);
    b.onclick = () => { s.ctrl = k; for (const x of box.children) x.setAttribute("aria-pressed", x === b); stop(); if (v.prep) v.prep(s); setupTransport(); t = v.transport ? v.transport.min : 0; draw(); }; box.append(b); });
  const tabs = g("svTabs"); tabs.replaceChildren();
  v.tabs.forEach(([k, l]) => { const b = document.createElement("button"); b.textContent = l; b.setAttribute("aria-pressed", k === s.tab);
    b.onclick = () => { s.tab = k; for (const x of tabs.children) x.setAttribute("aria-pressed", x === b); drawPanel(); }; tabs.append(b); });
  if (v.prep) v.prep(s);
  stop(); setupTransport(); t = v.transport ? (name === "shuffling" ? 0 : v.transport.min) : 0;
  if (name === "statistics") t = v.transport.max;
  if (name === "rl") t = v.transport.max;
  draw();
  scrollTo({top: 0, behavior: "smooth"});
}
function setupTransport() {
  const v = V[cur], tr = v.transport; g("svTransport").hidden = !tr; if (!tr) return;
  const split = tr.mark == null ? "0%" : (100 * (tr.mark - tr.min) / (tr.max - tr.min)) + "%";
  g("svTrack").style.setProperty("--split", split);
  g("svMark").hidden = tr.mark == null; g("svMark").textContent = tr.markLabel || "";
  g("svPh1").textContent = tr.ph[0]; g("svPh2").textContent = tr.ph[1];
  g("svT0").textContent = tr.t0; g("svT1").textContent = tr.t1;
}
function draw() { drawScene(); drawPanel(); syncTransport(); }
function drawScene() { const v = V[cur], s = S[cur]; g("svScene").innerHTML = v.scene(s, t); }
function drawPanel() { const v = V[cur], s = S[cur], tab = v.tabs.find(x => x[0] === s.tab) || v.tabs[0]; g("svPanel").innerHTML = tab[2](s, t); }
function syncTransport() { const tr = V[cur].transport; if (!tr) return; g("svScrub").value = Math.round(1000 * (t - tr.min) / (tr.max - tr.min)); g("svClock").textContent = tr.fmt(t); }
function tick(now) {
  const tr = V[cur] && V[cur].transport; if (!tr) return;
  t = Math.min(tr.max, t + Math.max(0, now - prev) / 1000 * (tr.max - tr.min) / tr.dur * Number(g("svSpeed").value)); prev = now;
  drawScene(); const s = S[cur]; if (["trace", "rank", "train", "keeps"].includes(s.tab)) drawPanel(); syncTransport();
  if (t >= tr.max) stop(); else frame = requestAnimationFrame(tick);
}
function play() { const tr = V[cur].transport; if (!tr) return; const pt = V[cur].playTab; if (pt && S[cur].tab !== pt) { S[cur].tab = pt; [...g("svTabs").children].forEach((b, i) => b.setAttribute("aria-pressed", V[cur].tabs[i][0] === pt)); drawPanel(); } if (t >= tr.max) t = tr.min; playing = true; prev = performance.now(); g("svSymbol").setAttribute("d", "M6 5h4v14H6ZM14 5h4v14h-4Z"); frame = requestAnimationFrame(tick); }
function stop() { cancelAnimationFrame(frame); playing = false; g("svSymbol").setAttribute("d", "M7 4L20 12L7 20Z"); }
function seek(v) { stop(); const tr = V[cur].transport; t = Math.max(tr.min, Math.min(tr.max, v)); draw(); }
g("svPlay").onclick = () => playing ? stop() : play();
g("svReset").onclick = () => seek(V[cur].transport.min);
g("svMark").onclick = () => seek(V[cur].transport.mark);
g("svScrub").oninput = e => { const tr = V[cur].transport; seek(tr.min + (tr.max - tr.min) * e.target.value / 1000); };
g("svScene").addEventListener("click", e => { const el = e.target.closest("[data-click]"); if (!el || !V[cur].click) return; V[cur].click(S[cur], el.dataset.click); draw(); });
for (const b of g("sections").children) b.onclick = () => { history.replaceState(null, "", b.dataset.view === "demo" ? location.pathname : "#" + b.dataset.view); setView(b.dataset.view); };
for (const b of g("experiments").children) b.addEventListener("click", () => { if (!g("demoView").hidden) return; history.replaceState(null, "", location.pathname + location.search); setView("demo"); });
// Methods: section-specific text while a section is shown
g("about").addEventListener("click", e => { if (g("sectionView").hidden) return; e.stopImmediatePropagation(); g("svMethodTitle").textContent = V[cur].title; g("svMethodBody").innerHTML = V[cur].methods || ""; g("svMethods").showModal(); }, true);
// Keyboard: in a section, Space/R/arrows drive the section playback instead of the demo
window.addEventListener("keydown", e => {
  if (g("sectionView").hidden || g("svMethods").open || e.altKey || e.metaKey || e.ctrlKey || e.target.tagName === "SELECT") return;
  const tr = V[cur].transport;
  if (e.code === "Space") { e.preventDefault(); e.stopPropagation(); if (tr && !e.repeat) (playing ? stop() : play()); }
  else if (e.code === "KeyR") { e.stopPropagation(); if (tr) seek(tr.min); }
  else if (e.code === "ArrowRight" || e.code === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); if (tr) seek(t + (e.code === "ArrowRight" ? 1 : -1) * (tr.max - tr.min) / 20); }
}, true);
window.addEventListener("keyup", e => { if (!g("sectionView").hidden && e.code === "Space") e.stopPropagation(); }, true);
addEventListener("hashchange", () => { const h = location.hash.slice(1); if (V[h] && h !== cur) setView(h); else if (!h && cur) setView("demo"); });
const initial = location.hash.slice(1);
if (V[initial]) setView(initial);
})();
