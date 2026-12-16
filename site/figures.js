// Figures 2-9 for the project page, drawn from presentation/results-data.js
// (written by scripts/export_results_site.py) so they match FlyScope.
(() => {
  const R = results;
  const C = {native: "#c8402a", null: "#2f6f6a", nullSoft: "#a9c6c2", ink: "#17150f", ink2: "#4a463c", rule: "#d6cfbf", warn: "#b07d1f", grey: "#b5ae9e"};
  const $ = id => document.getElementById(id);
  const put = (id, html) => { const n = $(id); if (n) n.innerHTML = html; };
  const svg = (w, h, body, label) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${body}</svg>`;
  const t = (x, y, s, cls = "ct", extra = "") => `<text x="${x}" y="${y}" class="${cls}" ${extra}>${s}</text>`;
  const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
  const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
  const nf = x => x.toLocaleString("en-US");
  const RUNG = {rung3_degree_strength_swap: "R3 · degree", rung4_region_swap: "R4 · region", rung5_spatial_swap: "R5 · spatial"};
  const mc = (run, test, rung) => R.mc.find(m => m.run === run && m.test === test && m.rung === rung);

  // ---- facts strip
  put("facts", [[nf(R.facts.neurons), "neurons simulated"], [nf(R.facts.edges), "signed connections"],
    ["25,000", "shuffled brains in the confirmatory run"], ["8", "hypotheses, rules fixed in advance"]]
    .map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join(""));

  // ---- Figure 2: null histograms
  const hist = (h, test, rung, digits, unit) => {
    const W = 320, H = 190, L = 8, Rr = 312, T = 58, B = 158;
    const lo = Math.min(h.edges[0], h.native), hi = Math.max(h.edges.at(-1), h.native * 1.02);
    const x = lin(lo, hi, L, Rr), ymax = Math.sqrt(Math.max(...h.counts)), y = v => B - Math.sqrt(v) / ymax * (B - T);
    let b = h.counts.map((c, i) => c ? `<rect x="${x(h.edges[i]).toFixed(1)}" y="${y(c).toFixed(1)}" width="${Math.max(.8, x(h.edges[i + 1]) - x(h.edges[i]) - .6).toFixed(1)}" height="${(B - y(c)).toFixed(1)}" fill="${C.nullSoft}"/>` : "").join("");
    const xn = x(h.native), m = mc("confirm-h1", test, rung), hit = m.reject;
    b += `<line x1="${L}" x2="${Rr}" y1="${B}" y2="${B}" class="ax"/>`;
    b += `<line x1="${xn}" x2="${xn}" y1="${T - 4}" y2="${B}" stroke="${C.native}" stroke-width="2"/>`;
    b += t(xn > W * .7 ? xn - 4 : xn + 4, T - 8, `native ${h.native.toFixed(digits)}`, "ct n", xn > W * .7 ? `text-anchor="end"` : "");
    b += t(L, 14, RUNG[rung], "ct h") + t(Rr, 14, `${nf(h.above)} / ${nf(h.n)} ≥ native`, "ct", `text-anchor="end"`);
    b += t(Rr, 29, `Holm p = ${m.holm < .001 ? m.holm.toExponential(0) : m.holm.toFixed(3)}${hit ? " ✓" : ""}`, "ct", `text-anchor="end" style="fill:${hit ? C.native : C.ink2}"`);
    b += t(L, B + 16, lo.toFixed(digits)) + t(Rr, B + 16, h.edges.at(-1).toFixed(digits) + unit, "ct", `text-anchor="end"`);
    return svg(W, H - 12, b, `${test}, ${RUNG[rung]} null distribution`);
  };
  const rungs = Object.keys(RUNG);
  put("figH1", rungs.map(r => `<div>${hist(R.hists.H1[r], "H1 response", r, 2, " Hz")}</div>`).join(""));
  put("figSep", rungs.map(r => `<div>${hist(R.hists.separability[r], "NMF separability", r, 3, "")}</div>`).join(""));

  // ---- Figure 3: native lesions
  (() => {
    const W = 640, H = 250, T = 30, B = 210, d = R.native.ddi, s = R.native.summary, y = lin(-10, 30, B, T);
    let b = t(0, 14, "Per-seed DDI (Hz)", "ct h");
    for (const v of [-10, 0, 10, 20, 30]) b += `<line x1="40" x2="270" y1="${y(v)}" y2="${y(v)}" class="grid-l"/>` + t(34, y(v) + 4, v, "ct", `text-anchor="end"`);
    const r = (i => () => ((i = (i * 9301 + 49297) % 233280) / 233280))(3);
    d.forEach(v => b += `<circle cx="${(110 + r() * 70).toFixed(1)}" cy="${y(v).toFixed(1)}" r="4" fill="${C.native}" fill-opacity=".35"/>`);
    b += `<rect x="200" y="${y(s.ddi.hi)}" width="10" height="${y(s.ddi.lo) - y(s.ddi.hi)}" fill="${C.native}"/><line x1="192" x2="218" y1="${y(s.ddi.mean)}" y2="${y(s.ddi.mean)}" stroke="${C.ink}" stroke-width="2"/>`;
    b += t(224, y(s.ddi.mean) + 4, `${s.ddi.mean.toFixed(1)} Hz`, "ct n") + t(224, y(s.ddi.mean) + 18, `p = 10⁻⁴`, "ct");
    b += t(40, B + 26, `32 seeds · 95% CI ${s.ddi.lo.toFixed(1)}–${s.ddi.hi.toFixed(1)}`);
    // deficits
    const rows = [["Lesion A · vinegar", s.A_vinegar], ["Lesion A · looming", s.A_looming_threat], ["Lesion B · vinegar", s.B_vinegar], ["Lesion B · looming", s.B_looming_threat]];
    const x = lin(-6, 20, 450, 630);
    b += t(330, 14, "Deficit vs matched control (Hz)", "ct h");
    b += `<line x1="${x(0)}" x2="${x(0)}" y1="${T}" y2="${B}" class="ax"/>`;
    rows.forEach(([lab, v], i) => {
      const yy = T + 14 + i * 44, own = (i === 0 || i === 3);
      b += t(330, yy + 12, lab, "ct", own ? `style="fill:${C.ink}"` : "");
      b += `<rect x="${Math.min(x(0), x(v.mean))}" y="${yy}" width="${Math.abs(x(v.mean) - x(0))}" height="16" fill="${own ? C.native : C.grey}"/>`;
      b += `<line x1="${x(v.lo)}" x2="${x(v.hi)}" y1="${yy + 8}" y2="${yy + 8}" stroke="${C.ink}"/>`;
      b += t(v.mean >= 0 ? x(Math.max(v.hi, v.mean)) + 6 : x(0) + 6, yy + 12, (v.mean > 0 ? "+" : "") + v.mean.toFixed(1));
    });
    b += t(330, B + 26, "own task in colour · negative = response rose");
    put("figLesion", svg(W, H, b, "Native lesion double-dissociation index and deficits"));
  })();

  // ---- Figure 4: replication grid
  (() => {
    const tests = [["H1 response", "Sensory response H"], ["NMF separability", "Task separation S"], ["lesion DDI", "Lesion DDI vs shuffles"], ["latent DDI", "Latent DDI (descriptive)"]];
    const runs = [["full-100-reanalysis", "Pilot", "100 draws"], ["full-1000", "Extended", "1,000 draws"], [null, "Confirmatory", "fresh seed"]];
    const cw = 78, ch = 34, X0 = 200, gap = 22, W = X0 + runs.length * (3 * cw + gap), H = 70 + tests.length * (ch + 6) + 10;
    let b = "";
    runs.forEach(([, name, sub], j) => {
      const x0 = X0 + j * (3 * cw + gap);
      b += t(x0, 16, name, "ct h") + t(x0 + 3 * cw - 6, 16, sub, "ct", `text-anchor="end"`);
      rungs.forEach((r, k) => b += t(x0 + k * cw + cw / 2 - 3, 48, RUNG[r].split(" · ")[0], "ct", `text-anchor="middle"`));
    });
    tests.forEach(([test, lab], i) => {
      const y0 = 60 + i * (ch + 6);
      b += t(0, y0 + ch / 2 + 4, lab, "ct h", `style="font-size:13.5px"`);
      runs.forEach(([run], j) => {
        const rr = run || (test === "H1 response" || test === "NMF separability" ? "confirm-h1" : "confirm-lesion");
        rungs.forEach((r, k) => {
          const m = mc(rr, test, r), x = X0 + j * (3 * cw + gap) + k * cw;
          if (!m) return;
          const pi = m.k / m.n;
          b += `<rect x="${x}" y="${y0}" width="${cw - 6}" height="${ch}" rx="4" fill="${m.reject ? C.native : "#fffdf7"}" stroke="${m.reject ? C.native : C.rule}"/>`;
          b += t(x + (cw - 6) / 2, y0 + ch / 2 + 4, pi === 0 ? "0" : pct(pi, pi < .1 ? 1 : 0), "ct", `text-anchor="middle" style="fill:${m.reject ? "#fff" : C.ink2}"`);
        });
      });
    });
    put("figGrid", svg(W, H, b, "Replication of each test across runs"));
  })();

  // ---- Figure 5: calibration
  (() => {
    const W = 460, H = 220, L = 46, B = 180, T = 24, keys = Object.keys(R.calibration), y = lin(0, .1, B, T), bw = 56;
    let b = "";
    for (const v of [0, .025, .05, .075, .1]) b += `<line x1="${L}" x2="${W}" y1="${y(v)}" y2="${y(v)}" class="grid-l"/>` + t(L - 6, y(v) + 4, pct(v, 1).replace(".0", ""), "ct", `text-anchor="end"`);
    b += `<line x1="${L}" x2="${W}" y1="${y(.05)}" y2="${y(.05)}" stroke="${C.ink}" stroke-dasharray="4 4"/>` + t(W, y(.05) - 6, "nominal α", "ct", `text-anchor="end"`);
    keys.forEach((k, i) => {
      const f = R.calibration[k].fpr, x = L + 24 + i * 80;
      b += `<rect x="${x}" y="${y(f)}" width="${bw}" height="${B - y(f)}" fill="${C.null}"/>` + t(x + bw / 2, y(f) + 16, pct(f), "ct", `text-anchor="middle" style="fill:#fff"`) + t(x + bw / 2, B + 18, "R" + (i + 1), "ct", `text-anchor="middle"`);
    });
    put("figCalib", svg(W, H, b, "False-positive rate on structureless networks per rung"));
  })();

  // ---- Figure 6: DDI as seeds are added
  (() => {
    const W = 460, H = 220, L = 40, Rr = 440, B = 180, T = 24, hs = R.native.history, s = R.native.summary.ddi;
    const x = lin(Math.log(2), Math.log(32), L + 20, Rr - 30), y = lin(0, 24, B, T);
    let b = "";
    for (const v of [0, 8, 16, 24]) b += `<line x1="${L}" x2="${Rr}" y1="${y(v)}" y2="${y(v)}" class="grid-l"/>` + t(L - 6, y(v) + 4, v, "ct", `text-anchor="end"`);
    b += `<rect x="${L}" y="${y(s.hi)}" width="${Rr - L}" height="${y(s.lo) - y(s.hi)}" fill="${C.native}" fill-opacity=".1"/>`;
    b += `<polyline fill="none" stroke="${C.ink}" stroke-width="1.5" points="${hs.map(h => `${x(Math.log(h.seeds))},${y(h.ddi)}`).join(" ")}"/>`;
    hs.forEach(h => b += `<circle cx="${x(Math.log(h.seeds))}" cy="${y(h.ddi)}" r="5" fill="${C.native}"/>` + t(x(Math.log(h.seeds)), B + 18, h.seeds, "ct", `text-anchor="middle"`) + t(x(Math.log(h.seeds)), y(h.ddi) - 10, h.ddi.toFixed(1), "ct", `text-anchor="middle"`));
    b += t(Rr, B + 34, "native seeds (log)", "ct", `text-anchor="end"`) + t(L, 12, "DDI (Hz) · band: 32-seed 95% CI", "ct");
    put("figSeeds", svg(W, H + 16, b, "Native DDI against number of seeds"));
  })();

  // ---- Figure 7: literature checks by pathway
  (() => {
    const V = {agrees: [C.null, "agrees"], partial: [C.warn, "partial"], disagrees: [C.native, "disagrees"], "n/c": [C.grey, "not comparable"]};
    const groups = [...new Set(R.validation.lit.map(l => l.pathway))], W = 640, rowH = 30, H = 52 + groups.length * rowH;
    let b = "", lx = 0;
    const tally = {}; R.validation.lit.forEach(l => tally[l.verdict] = (tally[l.verdict] || 0) + 1);
    Object.entries(V).forEach(([k, [c, lab]]) => { b += `<rect x="${lx}" y="4" width="12" height="12" rx="2" fill="${c}"/>` + t(lx + 18, 15, `${lab} (${tally[k] || 0})`); lx += 160; });
    groups.forEach((g, i) => {
      const y0 = 40 + i * rowH, rows = R.validation.lit.filter(l => l.pathway === g);
      b += t(0, y0 + 15, g, "ct h");
      rows.forEach((l, j) => b += `<g><title>${l.comparison} — ${V[l.verdict][1]}</title><rect x="${120 + j * 30}" y="${y0}" width="24" height="20" rx="3" fill="${V[l.verdict][0]}"/></g>`);
    });
    put("figLit", svg(W, H, b, "Agreement of the simulated brain with 27 published findings"));
  })();

  // ---- Figure 9: untrained pathways
  (() => {
    const rows = R.rl.untrained, cols = [["rung3_degree_strength_swap", "R3", C.nullSoft], ["rung4_region_swap", "R4", "#6f9e99"], ["rung5_spatial_swap", "R5", C.null], ["rl", "learned", C.ink]];
    const W = 600, L = 120, Rr = 580, T = 40, gh = 50, H = T + rows.length * gh + 30, x = v => lin(Math.log(.05), Math.log(20), L, Rr)(Math.log(v));
    let b = "";
    cols.forEach(([, lab, c], i) => b += `<rect x="${L + i * 90}" y="4" width="12" height="12" rx="2" fill="${c}"/>` + t(L + i * 90 + 18, 15, lab));
    for (const v of [.1, .5, 1, 2, 10]) b += `<line x1="${x(v)}" x2="${x(v)}" y1="${T - 8}" y2="${H - 26}" class="grid-l"/>` + t(x(v), H - 10, v + "×", "ct", `text-anchor="middle"`);
    b += `<line x1="${x(1)}" x2="${x(1)}" y1="${T - 8}" y2="${H - 26}" stroke="${C.native}" stroke-width="1.5"/>` + t(x(1) + 4, T - 12, "native", "ct n");
    rows.forEach((r, i) => {
      const y0 = T + i * gh;
      b += t(0, y0 + 24, r.task.replace(/_/g, " ").replace("co2", "CO₂").replace("lc4", "LC4"), "ct h");
      cols.forEach(([k, , c], j) => { const v = r[k]; b += `<rect x="${Math.min(x(1), x(v))}" y="${y0 + j * 10}" width="${Math.abs(x(v) - x(1))}" height="8" fill="${c}"/>`; });
    });
    put("figUntrained", svg(W, H, b, "Response of untrained pathways relative to native"));
  })();

  // ---- BibTeX copy
  document.querySelectorAll(".copy").forEach(btn => btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($(btn.dataset.copy).textContent); btn.textContent = "Copied"; }
    catch { btn.textContent = "Select and copy"; }
    setTimeout(() => btn.textContent = "Copy", 1600);
  }));
})();
