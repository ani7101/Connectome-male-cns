// Toy leaky integrate-and-fire network with the same update rule and default
// parameters as src/connectome/sim.py (DEFAULT_SIM_CFG). Only the wiring is a
// small made-up graph: 8 input cells -> 24 relay cells -> 24 relay cells -> 4 readouts.
(function (root) {
  const CFG = {dt: 0.5, duration: 1000, onset: 250, tauMem: 20, tauSyn: 5, vRest: -52, vReset: -52, vThresh: -45,
    tRef: 2, wScale: 0.15, inhGain: 1.1, bgRate: 25, bgAmp: 4.5, noise: 1.0};

  function rng(seed) {
    let s = seed >>> 0;
    const u = () => { s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    let spare = null;
    u.normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let a, b, r; do { a = 2 * u() - 1; b = 2 * u() - 1; r = a * a + b * b; } while (!r || r >= 1); const m = Math.sqrt(-2 * Math.log(r) / r); spare = b * m; return a * m; };
    return u;
  }

  // layers: 0 input, 1 relay A, 2 relay B, 3 readout
  function makeNetwork(seed = 3) {
    const r = rng(seed), sizes = [8, 24, 24, 4], layer = [], cells = [];
    sizes.forEach((n, l) => { for (let i = 0; i < n; i++) { layer.push(l); cells.push(l === 0 || l === 3 ? 1 : (r() < 0.2 ? -1 : 1)); } });
    const N = layer.length, edges = [];
    const ids = l => layer.map((x, i) => x === l ? i : -1).filter(i => i >= 0);
    const connect = (from, to, p, wmin, wmax) => from.forEach(a => to.forEach(b => { if (a !== b && r() < p) edges.push([a, b, wmin + Math.floor(r() * (wmax - wmin + 1))]); }));
    connect(ids(0), ids(1), 0.5, 40, 70);
    connect(ids(1), ids(2), 0.35, 35, 60);
    connect(ids(2), ids(3), 0.6, 20, 40);
    connect(ids(1), ids(1), 0.08, 5, 15);
    connect(ids(2), ids(2), 0.08, 5, 15);
    return {N, layer, sign: cells, edges, inputs: ids(0), readouts: ids(3)};
  }

  // drive: {amp, ramp} or null for the blank; `cut` is a Set of lesioned cells whose outgoing synapses are removed.
  // Returns spikes [[t, i]], per-neuron post-onset counts and rates, voltage traces for `watch` (spikes drawn at -30 mV).
  function simulate(net, drive, seed, watch = [], cut = null) {
    const c = CFG, r = rng(seed), N = net.N, steps = Math.round(c.duration / c.dt);
    const aMem = Math.exp(-c.dt / c.tauMem), aSyn = Math.exp(-c.dt / c.tauSyn), refSteps = Math.round(c.tRef / c.dt);
    const bgP = c.bgRate * c.dt / 1000;
    const out = Array.from({length: N}, () => []);
    for (const [a, b, w] of net.edges) if (!cut || !cut.has(a)) out[a].push([b, w * (net.sign[a] < 0 ? -c.inhGain : 1)]);
    const v = new Float64Array(N).fill(c.vRest), g = new Float64Array(N), ref = new Int32Array(N), rec = new Float64Array(N);
    const isIn = new Uint8Array(N); net.inputs.forEach(i => isIn[i] = 1);
    const spikes = [], post = new Int32Array(N), traces = watch.map(() => new Float32Array(steps)), driveTrace = new Float32Array(steps);
    let fired = [];
    for (let k = 0; k < steps; k++) {
      const t = k * c.dt;
      rec.fill(0);
      for (const a of fired) for (const [b, w] of out[a]) rec[b] += w;
      let ext = 0;
      if (drive && t >= c.onset) ext = drive.amp * (drive.ramp ? 0.3 + 0.7 * Math.min(1, (t - c.onset) / (c.duration - c.onset)) : 1);
      driveTrace[k] = ext;
      const next = [];
      for (let i = 0; i < N; i++) {
        // same random draws in stimulus and blank: one Poisson draw and one normal per neuron per step
        const bg = r() < bgP ? c.bgAmp : 0, nz = c.noise * r.normal();
        g[i] = aSyn * g[i] + c.wScale * rec[i] + bg;
        v[i] = c.vRest + (v[i] - c.vRest) * aMem + (1 - aMem) * (g[i] + (isIn[i] ? ext : 0)) + nz;
        if (ref[i] > 0) { v[i] = c.vReset; ref[i]--; }
        if (v[i] >= c.vThresh && ref[i] === 0) { v[i] = c.vReset; ref[i] = refSteps; next.push(i); spikes.push([t, i]); if (t >= c.onset) post[i]++; }
      }
      watch.forEach((i, j) => traces[j][k] = next.includes(i) ? -30 : v[i]);
      fired = next;
    }
    const win = (c.duration - c.onset) / 1000;
    return {spikes, post, rates: Array.from(post, n => n / win), traces, driveTrace, steps};
  }

  root.LIF = {CFG, makeNetwork, simulate, rng};
  if (typeof module !== "undefined") module.exports = root.LIF;
})(typeof window !== "undefined" ? window : globalThis);
