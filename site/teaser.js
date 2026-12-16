// Figure 1: the wiring ladder on a toy network. Each rung applies its real
// constraint rule (see Table 1) to a small graph; numbers come from results-data.js.
(() => {
  const R = results, NS = "http://www.w3.org/2000/svg";
  const svg = document.getElementById("ladderSvg");
  if (!svg) return;
  const rng = seed => () => { seed |= 0; seed = seed + 0x6d2b79f5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

  // ---- toy connectome: three regions laid out left to right
  const REG = [{name: "visual", cx: 120, cy: 190}, {name: "central", cx: 320, cy: 200}, {name: "olfactory", cx: 520, cy: 190}];
  const rand = rng(7), nodes = [];
  REG.forEach((g, r) => {
    for (let k = 0; k < 14; k++) {
      const a = rand() * Math.PI * 2, d = Math.sqrt(rand());
      nodes.push({r, x: g.cx + Math.cos(a) * d * 88, y: g.cy + Math.sin(a) * d * 122, sign: rand() < .22 ? -1 : 1, role: ""});
    }
  });
  const byDist = (pt, list) => list.slice().sort((a, b) => Math.hypot(nodes[a].x - pt.x, nodes[a].y - pt.y) - Math.hypot(nodes[b].x - pt.x, nodes[b].y - pt.y));
  const ids = r => nodes.map((n, i) => i).filter(i => nodes[i].r === r);
  const inputs = [...byDist({x: 30, y: 190}, ids(0)).slice(0, 3), ...byDist({x: 610, y: 190}, ids(2)).slice(0, 3)];
  const outputs = byDist({x: 320, y: 340}, ids(1)).slice(0, 2);
  inputs.forEach(i => { nodes[i].role = "in"; nodes[i].sign = 1; });
  outputs.forEach(i => { nodes[i].role = "out"; nodes[i].sign = 1; });
  const dist = (a, b) => Math.hypot(nodes[a].x - nodes[b].x, nodes[a].y - nodes[b].y);

  const key = (a, b) => a * 1000 + b, E0 = [], seen = new Set();
  const add = (a, b) => { if (a !== b && !seen.has(key(a, b))) { seen.add(key(a, b)); E0.push({a, b, w: 1 + Math.floor(rand() * 3), s: nodes[a].sign}); } };
  // local wiring, denser within a region
  for (let a = 0; a < nodes.length; a++) for (let b = 0; b < nodes.length; b++) {
    const p = (nodes[a].r === nodes[b].r ? .62 : .2) * Math.exp(-dist(a, b) / 58);
    if (rand() < p) add(a, b);
  }
  // the two sensory pathways: inputs -> relays -> readouts, all excitatory
  const relay = (from, to) => { const mid = byDist({x: (nodes[from].x + nodes[to].x) / 2, y: (nodes[from].y + nodes[to].y) / 2}, nodes.map((n, i) => i).filter(i => nodes[i].sign > 0 && !nodes[i].role))[0]; add(from, mid); add(mid, to); };
  inputs.forEach((i, k) => relay(i, outputs[k < 3 ? 0 : 1]));
  const M = E0.length;

  // ---- one sampler per rung
  const shuffleR1 = (r, bySign) => {
    const out = [], used = new Set(), ws = E0.map(e => ({w: e.w, s: e.s}));
    for (let i = ws.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [ws[i], ws[j]] = [ws[j], ws[i]]; }
    ws.forEach(({w, s}) => {
      const pool = bySign ? nodes.map((n, i) => i).filter(i => nodes[i].sign === s) : nodes.map((n, i) => i);
      let a, b; do { a = pool[Math.floor(r() * pool.length)]; b = Math.floor(r() * nodes.length); } while (a === b || used.has(key(a, b)));
      used.add(key(a, b)); out.push({a, b, w, s});
    });
    return out;
  };
  const swaps = (r, ok) => {
    const E = E0.map(e => ({...e})), used = new Set(E.map(e => key(e.a, e.b)));
    for (let t = 0; t < 30 * M; t++) {
      const i = Math.floor(r() * M), j = Math.floor(r() * M), x = E[i], y = E[j];
      if (i === j || x.w !== y.w || x.s !== y.s || x.a === y.b || y.a === x.b) continue;
      if (used.has(key(x.a, y.b)) || used.has(key(y.a, x.b)) || !ok(x, y)) continue;
      used.delete(key(x.a, x.b)); used.delete(key(y.a, y.b));
      [x.b, y.b] = [y.b, x.b];
      used.add(key(x.a, x.b)); used.add(key(y.a, y.b));
    }
    return E;
  };
  const RADIUS = 200;
  const RUNGS = [
    () => E0,
    () => shuffleR1(rng(11), false),
    () => shuffleR1(rng(12), true),
    () => swaps(rng(13), () => true),
    () => swaps(rng(14), (x, y) => nodes[x.b].r === nodes[y.b].r),
    () => swaps(rng(15), (x, y) => nodes[x.b].r === nodes[y.b].r && dist(x.a, y.b) <= RADIUS && dist(y.a, x.b) <= RADIUS),
  ].map(f => f());

  // native edges on a short excitatory route from an input to a readout
  const routeEdges = E => {
    const hot = new Set(), adj = nodes.map(() => []);
    E.forEach((e, k) => { if (e.s > 0) adj[e.a].push([e.b, k]); });
    for (const src of inputs) {
      const prev = new Map([[src, null]]); let frontier = [src];
      for (let d = 0; d < 3 && frontier.length; d++) {
        const next = [];
        for (const u of frontier) for (const [v, k] of adj[u]) if (!prev.has(v)) { prev.set(v, [u, k]); next.push(v); }
        frontier = next;
      }
      for (const o of outputs) if (prev.has(o)) { let v = o; while (prev.get(v)) { const [u, k] = prev.get(v); hot.add(k); v = u; } }
    }
    return hot;
  };

  // ---- drawing
  const el = (tag, at, parent) => { const n = document.createElementNS(NS, tag); for (const k in at) n.setAttribute(k, at[k]); parent && parent.appendChild(n); return n; };
  REG.forEach(g => {
    el("ellipse", {cx: g.cx, cy: g.cy, rx: 104, ry: 140, fill: "none", stroke: "#d6cfbf", "stroke-dasharray": "2 5"}, svg);
    el("text", {x: g.cx, y: 30, "text-anchor": "middle", class: "ct", "letter-spacing": "1.5"}, svg).textContent = g.name.toUpperCase();
  });
  const gE = el("g", {}, svg), gN = el("g", {}, svg);
  const lines = E0.map(() => el("path", {fill: "none", "stroke-linecap": "round"}, gE));
  nodes.forEach(n => {
    if (n.role === "out") el("rect", {x: n.x - 6, y: n.y - 6, width: 12, height: 12, transform: `rotate(45 ${n.x} ${n.y})`, fill: "#c8402a"}, gN);
    else el("circle", {cx: n.x, cy: n.y, r: n.role === "in" ? 6 : 3.6, fill: n.role === "in" ? "#c8402a" : n.sign > 0 ? "#17150f" : "#fffdf7", stroke: "#17150f", "stroke-width": n.sign > 0 ? 0 : 1.4}, gN);
  });
  const legend = el("text", {x: 320, y: 384, "text-anchor": "middle", class: "ct"}, svg);

  const curve = (ax, ay, bx, by) => { const mx = (ax + bx) / 2, my = (ay + by) / 2, dx = bx - ax, dy = by - ay; return `M${ax.toFixed(1)} ${ay.toFixed(1)}Q${(mx - dy * .12).toFixed(1)} ${(my + dx * .12).toFixed(1)} ${bx.toFixed(1)} ${by.toFixed(1)}`; };
  let cur = E0.map(e => [nodes[e.a].x, nodes[e.a].y, nodes[e.b].x, nodes[e.b].y]), anim = 0;
  const ROUTE = new Set([...routeEdges(E0)].map(k => key(E0[k].a, E0[k].b)));
  const paint = (E, coords) => {
    const hot = new Set(E.map((e, k) => ROUTE.has(key(e.a, e.b)) && e.s > 0 ? k : -1).filter(k => k >= 0));
    lines.forEach((p, k) => {
      const [ax, ay, bx, by] = coords[k], h = hot.has(k);
      p.setAttribute("d", curve(ax, ay, bx, by));
      p.setAttribute("stroke", h ? "#c8402a" : E[k].s > 0 ? "#17150f" : "#2f6f6a");
      p.setAttribute("stroke-width", h ? 2.2 : .5 + E[k].w * .35);
      p.setAttribute("stroke-opacity", h ? .95 : .26);
      p.setAttribute("stroke-dasharray", E[k].s > 0 ? "" : "3 3");
    });
    legend.textContent = `${M} edges · inhibitory dashed · native sensory-route connections kept: ${hot.size} / ${ROUTE.size}`;
  };
  const show = r => {
    const E = RUNGS[r], to = E.map(e => [nodes[e.a].x, nodes[e.a].y, nodes[e.b].x, nodes[e.b].y]), from = cur.map(c => c.slice());
    cancelAnimationFrame(anim);
    const t0 = performance.now(), dur = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 750;
    const step = now => {
      const u = dur ? Math.min(1, (now - t0) / dur) : 1, s = u < .5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      cur = from.map((f, k) => f.map((v, j) => v + (to[k][j] - v) * s));
      paint(E, cur);
      if (u < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
    card(r);
  };

  // ---- side card with real MaleCNS numbers
  const RK = ["", "rung1_full_shuffle", "rung2_sign_shuffle", "rung3_degree_strength_swap", "rung4_region_swap", "rung5_spatial_swap"];
  const TXT = [
    ["Native wiring", "The reconstructed connectome", "One male fly’s central nervous system, read synapse by synapse. Every test on this page ranks this graph among its shuffles.", []],
    ["Rung 1 · full shuffle", "Weights on random pairs", "The signed weights are dropped onto random pairs of neurons. Hubs, signs, regions and routes are all lost.", ["edge count", "weight values"]],
    ["Rung 2 · sign shuffle", "Keep who excites and who inhibits", "Each weight is reassigned only among neurons of the same transmitter sign.", ["edge count", "weight values", "presynaptic sign"]],
    ["Rung 3 · degree swap", "Keep every neuron’s degree", "Equal-weight edges A→B and C→D trade partners. Each neuron keeps its exact in- and out-degree and signed strength.", ["edge count", "weight values", "presynaptic sign", "in/out degree", "signed strength"]],
    ["Rung 4 · region swap", "Keep the region-to-region matrix", "Swaps only between targets in the same superclass, so the count of edges between every pair of regions is fixed.", ["edge count", "weight values", "presynaptic sign", "in/out degree", "signed strength", "region matrix"]],
    ["Rung 5 · spatial swap", "Keep wiring short", "Swaps only between neurons close enough to plausibly connect. Only the specific partners change.", ["edge count", "weight values", "presynaptic sign", "in/out degree", "signed strength", "region matrix", "wiring length"]],
  ];
  const H = R.hists.H1, S = R.hists.separability, native = H.rung5_spatial_swap.native;
  const fmt = (x, d = 2) => x.toFixed(d), nfmt = x => x.toLocaleString("en-US");
  const bars = (rows, max) => {
    const W = 300, rowH = 26;
    return `<svg viewBox="0 0 ${W} ${rows.length * rowH + 4}" role="img" aria-label="Mean sensory response, native versus shuffles">` + rows.map(([lab, v, col], i) => {
      const y = i * rowH + 2, w = Math.max(2, v / max * (W - 150));
      return `<text x="0" y="${y + 16}" class="ct">${lab}</text><rect x="92" y="${y + 5}" width="${w.toFixed(1)}" height="14" rx="2" fill="${col}"/><text x="${(98 + w).toFixed(1)}" y="${y + 16}" class="ct" style="fill:${col}">${fmt(v)} Hz</text>`;
    }).join("") + `</svg>`;
  };
  const card = r => {
    const [k, t, p, keeps] = TXT[r], prev = r ? TXT[r - 1][3] : [];
    document.getElementById("rungKicker").textContent = k;
    document.getElementById("rungTitle").textContent = t;
    document.getElementById("rungText").textContent = p;
    document.getElementById("rungKeeps").innerHTML = keeps.map(x => `<li class="${prev.includes(x) ? "" : "new"}">${x}</li>`).join("");
    const out = document.getElementById("rungReadout");
    if (r === 0) {
      out.innerHTML = `<p class="kicker">MaleCNS · confirmatory run</p>` + bars([["native", native, "#c8402a"]], 8) +
        `<p class="note">Sensory response H = ${fmt(native)} Hz · task separation S = ${fmt(S.rung3_degree_strength_swap.native, 3)}</p>`;
    } else if (r < 3) {
      out.innerHTML = `<p class="kicker">MaleCNS · confirmatory run</p><p class="note" style="color:#c8402a">All 5,000 brains fail the activity guard: firing runs away. These rungs cannot carry any sensory signal.</p>`;
    } else {
      const h = H[RK[r]], s = S[RK[r]];
      out.innerHTML = `<p class="kicker">MaleCNS · 5,000 shuffles</p>` + bars([["native", native, "#c8402a"], ["shuffle mean", h.mean, "#2f6f6a"]], 8) +
        `<p class="note">${nfmt(h.above)} / ${nfmt(h.n)} shuffles reach the native response · ${nfmt(s.above)} / ${nfmt(s.n)} reach its task separation</p>`;
    }
  };

  const btns = [...document.querySelectorAll(".rung-picker button")];
  const select = r => { btns.forEach(b => b.setAttribute("aria-checked", String(+b.dataset.rung === r))); show(r); };
  btns.forEach(b => {
    b.addEventListener("click", () => select(+b.dataset.rung));
    b.addEventListener("keydown", e => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (d) { const r = (+b.dataset.rung + d + 6) % 6; select(r); btns[r].focus(); } });
  });
  paint(E0, cur); card(0);
})();
