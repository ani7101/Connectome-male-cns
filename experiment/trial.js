// Sections 1-3: live toy trial (raster, drive, voltage, spikes -> one number) and the shared tooltip.
(() => {
  // ---------- tooltip, shared with analysis.js
  const tipEl = document.getElementById("tip");
  const Tip = {
    show(html, x, y) {
      tipEl.innerHTML = html; tipEl.classList.add("show");
      const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
      tipEl.style.left = Math.min(innerWidth - w - 10, Math.max(10, x + 14)) + "px";
      tipEl.style.top = (y + h + 24 > innerHeight ? y - h - 12 : y + 18) + "px";
    },
    hide() { tipEl.classList.remove("show"); },
  };
  window.Tip = Tip;
  document.addEventListener("mouseover", e => { const el = e.target.closest("[data-tip]"); if (el) Tip.show(el.dataset.tip, e.clientX, e.clientY); });
  document.addEventListener("mousemove", e => { const el = e.target.closest("[data-tip]"); if (el) Tip.show(el.dataset.tip, e.clientX, e.clientY); });
  document.addEventListener("mouseout", e => { if (e.target.closest("[data-tip]")) Tip.hide(); });
  document.addEventListener("focusin", e => { const el = e.target.closest("[data-tip]"); if (el) { const r = el.getBoundingClientRect(); Tip.show(el.dataset.tip, r.left, r.bottom); } });
  document.addEventListener("focusout", () => Tip.hide());

  // ---------- state
  const C = {native: "#c8402a", ink: "#17150f", ink2: "#4a463c", ink3: "#8a8474", null: "#2f6f6a", warn: "#b07d1f", rule: "#d6cfbf", paper2: "#ece7db", grey: "#b5ae9e"};
  const L = LIF, cfg = L.CFG, net = L.makeNetwork(3);
  const LAYER = ["input", "relay A", "relay B", "readout"];
  const S = {task: "const", seed: 0, t: 0, playing: false, sel: net.readouts[0], stim: null, blank: null};
  const drive = () => ({amp: 8, ramp: S.task === "ramp"});
  const color = i => net.layer[i] === 0 ? C.native : net.layer[i] === 3 ? C.warn : net.sign[i] < 0 ? C.null : C.ink;
  const name = i => { const l = net.layer[i], k = net.layer.slice(0, i).filter(x => x === l).length + 1; return `${LAYER[l]} ${k}${l === 1 || l === 2 ? (net.sign[i] < 0 ? " (inhibitory)" : " (excitatory)") : ""}`; };
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

  const run = () => { S.stim = L.simulate(net, drive(), S.seed, [S.sel]); S.blank = L.simulate(net, null, S.seed, [S.sel]); };

  // ---------- raster
  const rc = document.getElementById("raster"), rx = rc.getContext("2d");
  const R = {L: 92, Rr: 1180, panels: [[34, 290], [354, 610]]};
  const xOf = t => R.L + t / cfg.duration * (R.Rr - R.L), rowH = (R.panels[0][1] - R.panels[0][0]) / net.N;
  function drawRaster() {
    rx.clearRect(0, 0, rc.width, rc.height);
    rx.font = "500 22px 'IBM Plex Sans', sans-serif"; rx.textBaseline = "alphabetic";
    [["Stimulus run", S.stim], ["Blank run · same seed, no stimulus", S.blank]].forEach(([title, sim], p) => {
      const [y0, y1] = R.panels[p];
      rx.fillStyle = "#fffdf7"; rx.fillRect(R.L, y0, R.Rr - R.L, y1 - y0);
      rx.fillStyle = C.paper2; rx.fillRect(R.L, y0, xOf(cfg.onset) - R.L, y1 - y0);
      rx.fillStyle = C.ink; rx.fillText(title, R.L, y0 - 10);
      // layer labels
      rx.font = "400 16px 'IBM Plex Mono', monospace"; rx.fillStyle = C.ink3; rx.textAlign = "right";
      [0, 1, 2, 3].forEach(l => { const ids = net.layer.map((x, i) => x === l ? i : -1).filter(i => i >= 0); rx.fillText(LAYER[l], R.L - 8, y0 + (ids[0] + ids.length / 2) * rowH + 5); });
      rx.textAlign = "left"; rx.font = "500 22px 'IBM Plex Sans', sans-serif";
      for (const [t, i] of sim.spikes) { if (t > S.t) break; rx.fillStyle = color(i); rx.fillRect(xOf(t) - 1, y0 + i * rowH, 2.4, Math.max(2, rowH - 1)); }
      if (S.sel != null) { rx.strokeStyle = C.native; rx.lineWidth = 1; rx.strokeRect(R.L, y0 + S.sel * rowH - .5, R.Rr - R.L, rowH + 1); }
      rx.strokeStyle = C.native; rx.lineWidth = 2; rx.beginPath(); rx.moveTo(xOf(cfg.onset), y0); rx.lineTo(xOf(cfg.onset), y1); rx.stroke();
    });
    // time axis + cursor
    rx.fillStyle = C.ink3; rx.font = "400 16px 'IBM Plex Mono', monospace"; rx.textAlign = "center";
    for (let t = 0; t <= 1000; t += 250) rx.fillText(t + " ms", xOf(t), 316);
    rx.fillStyle = C.native; rx.fillText("onset", xOf(cfg.onset), 26); rx.textAlign = "left";
    rx.strokeStyle = C.ink; rx.lineWidth = 1.5; rx.beginPath(); rx.moveTo(xOf(S.t), 30); rx.lineTo(xOf(S.t), 612); rx.stroke();
  }
  rc.addEventListener("mousemove", e => {
    const b = rc.getBoundingClientRect(), x = (e.clientX - b.left) * rc.width / b.width, y = (e.clientY - b.top) * rc.height / b.height;
    const p = R.panels.findIndex(([y0, y1]) => y >= y0 && y <= y1);
    if (p < 0 || x < R.L || x > R.Rr) return Tip.hide();
    const t = (x - R.L) / (R.Rr - R.L) * cfg.duration, i = Math.min(net.N - 1, Math.floor((y - R.panels[p][0]) / rowH));
    const sim = p ? S.blank : S.stim, nsp = sim.post[i];
    Tip.show(`<b>${name(i)}</b><br>${p ? "Blank" : "Stimulus"} run · t = ${t.toFixed(0)} ms<br>${t < cfg.onset ? "Warm-up: spikes here are not scored." : "Scored window: spikes here are counted."}<br>Spikes after onset: ${nsp} → ${(nsp / .75).toFixed(1)} Hz<br><span style="opacity:.7">click to follow this neuron</span>`, e.clientX, e.clientY);
  });
  rc.addEventListener("mouseleave", () => Tip.hide());
  rc.addEventListener("click", e => {
    const b = rc.getBoundingClientRect(), y = (e.clientY - b.top) * rc.height / b.height;
    const p = R.panels.findIndex(([y0, y1]) => y >= y0 && y <= y1); if (p < 0) return;
    S.sel = Math.min(net.N - 1, Math.floor((y - R.panels[p][0]) / rowH)); run(); drawPipe(); refresh();
  });

  // ---------- drive trace
  const dc = document.getElementById("driveCv"), dx = dc.getContext("2d");
  function drawDrive() {
    dx.clearRect(0, 0, dc.width, dc.height);
    const y = v => 100 - v / 10 * 80, tr = S.stim.driveTrace;
    dx.fillStyle = C.ink3; dx.font = "400 16px 'IBM Plex Mono', monospace"; dx.fillText("input current", 0, 24);
    dx.strokeStyle = C.rule; dx.beginPath(); dx.moveTo(R.L, y(0)); dx.lineTo(R.Rr, y(0)); dx.stroke();
    dx.strokeStyle = C.native; dx.lineWidth = 2.5; dx.beginPath();
    const kMax = Math.min(tr.length - 1, Math.floor(S.t / cfg.dt));
    for (let k = 0; k <= kMax; k += 4) { const X = xOf(k * cfg.dt), Y = y(tr[k]); k ? dx.lineTo(X, Y) : dx.moveTo(X, Y); }
    dx.stroke(); dx.lineWidth = 1;
  }
  dc.addEventListener("mousemove", e => { const b = dc.getBoundingClientRect(), x = (e.clientX - b.left) * dc.width / b.width; if (x < R.L) return Tip.hide(); const t = (x - R.L) / (R.Rr - R.L) * cfg.duration;
    Tip.show(`Current injected into the 8 input cells.<br>t = ${t.toFixed(0)} ms: ${t < cfg.onset ? "off (warm-up)" : S.task === "ramp" ? "ramping toward full strength" : "constant"}<br>Strength set so inputs fire ≈ 40 Hz.`, e.clientX, e.clientY); });
  dc.addEventListener("mouseleave", () => Tip.hide());

  // ---------- voltage trace
  const vc = document.getElementById("vCv"), vx = vc.getContext("2d");
  const V = {L: 70, Rr: 1180, T: 20, B: 340}, vy = v => V.B - (v + 62) / 34 * (V.B - V.T), vxOf = t => V.L + t / cfg.duration * (V.Rr - V.L);
  function drawV() {
    vx.clearRect(0, 0, vc.width, vc.height);
    vx.fillStyle = C.paper2; vx.fillRect(V.L, V.T, vxOf(cfg.onset) - V.L, V.B - V.T);
    vx.font = "400 16px 'IBM Plex Mono', monospace"; vx.fillStyle = C.ink3;
    [[-45, "threshold −45"], [-52, "rest −52"]].forEach(([v, lab]) => { vx.setLineDash([6, 6]); vx.strokeStyle = C.ink3; vx.beginPath(); vx.moveTo(V.L, vy(v)); vx.lineTo(V.Rr, vy(v)); vx.stroke(); vx.setLineDash([]); vx.fillText(lab, V.Rr - 150, vy(v) - 6); });
    for (let v = -60; v <= -30; v += 10) vx.fillText(v, 10, vy(v) + 5);
    for (let t = 0; t <= 1000; t += 250) vx.fillText(t + " ms", vxOf(t) - 22, V.B + 26);
    const kMax = Math.min(S.stim.steps - 1, Math.floor(S.t / cfg.dt));
    [[S.blank.traces[0], C.grey, 1.2], [S.stim.traces[0], C.native, 1.6]].forEach(([tr, col, w]) => {
      vx.strokeStyle = col; vx.lineWidth = w; vx.beginPath();
      for (let k = 0; k <= kMax; k++) { const X = vxOf(k * cfg.dt), Y = vy(Math.max(-62, tr[k])); k ? vx.lineTo(X, Y) : vx.moveTo(X, Y); }
      vx.stroke();
    });
    vx.lineWidth = 1;
    document.getElementById("nName").textContent = name(S.sel);
  }
  vc.addEventListener("mousemove", e => { const b = vc.getBoundingClientRect(), x = (e.clientX - b.left) * vc.width / b.width; if (x < V.L) return Tip.hide();
    const t = (x - V.L) / (V.Rr - V.L) * cfg.duration, k = Math.min(S.stim.steps - 1, Math.max(0, Math.round(t / cfg.dt)));
    const f = v => v === -30 ? "spike" : v.toFixed(1) + " mV";
    Tip.show(`<b>${name(S.sel)}</b> · t = ${t.toFixed(1)} ms<br>stimulus: ${f(S.stim.traces[0][k])}<br>blank: ${f(S.blank.traces[0][k])}<br><span style="opacity:.7">Before onset the two runs are identical: same noise, no stimulus yet.</span>`, e.clientX, e.clientY); });
  vc.addEventListener("mouseleave", () => Tip.hide());

  // ---------- spikes -> one number
  const pipe = document.getElementById("pipe");
  function drawPipe() {
    const ro = net.readouts, cell = net.layer[S.sel] === 3 ? S.sel : ro[0];
    const cs = S.stim.post[cell], cb = S.blank.post[cell], rs = cs / .75, rb = cb / .75;
    const deltas = ro.map(i => S.stim.rates[i] - S.blank.rates[i]), m = mean(deltas);
    const seeds = [0, 1, 2, 3, 4, 5, 6, 7].map(sd => sd === S.seed ? m : (() => { const a = L.simulate(net, drive(), sd), b = L.simulate(net, null, sd); return mean(ro.map(i => a.rates[i] - b.rates[i])); })());
    const H = mean(seeds), mx = Math.max(...deltas, ...seeds, 1) * 1.15;
    const bars = (vals, hl) => `<svg viewBox="0 0 160 70">${vals.map((v, j) => { const h = Math.max(1, Math.abs(v) / mx * 56); return `<rect x="${8 + j * (144 / vals.length)}" y="${v >= 0 ? 60 - h : 60}" width="${144 / vals.length - 6}" height="${h}" fill="${j === hl ? C.native : C.grey}"><title>${v.toFixed(1)} Hz</title></rect>`; }).join("")}<line x1="4" x2="156" y1="60" y2="60" stroke="${C.ink}"/><line x1="4" x2="156" y1="${60 - (vals === seeds ? H : m) / mx * 56}" y2="${60 - (vals === seeds ? H : m) / mx * 56}" stroke="${C.ink}" stroke-dasharray="3 3"/></svg>`;
    const ticks = sim => `<svg viewBox="0 0 160 26"><rect x="0" y="0" width="${160 * .25}" height="26" fill="${C.paper2}"/>${S[sim].spikes.filter(([, i]) => i === cell).map(([t]) => `<line x1="${t / 1000 * 160}" x2="${t / 1000 * 160}" y1="3" y2="23" stroke="${t >= 250 ? (sim === "stim" ? C.native : C.ink3) : C.grey}"/>`).join("")}</svg>`;
    pipe.innerHTML = `
      <div data-tip="Every spike of this readout cell at or after 250 ms is counted. Spikes in the grey warm-up are ignored."><span class="n">1</span><h4>Count spikes after onset</h4>${ticks("stim")}${ticks("blank")}<div class="big">${cs} <small style="font-size:14px;color:${C.ink3}">vs ${cb}</small></div><p>${name(cell)}: stimulus vs blank</p></div>
      <div data-tip="Rate = count ÷ 0.75 s. This is exactly the average firing rate over the 750 ms window: all timing inside the window is lost here."><span class="n">2</span><h4>÷ 0.75 s = rate</h4><div class="big">${rs.toFixed(1)} Hz</div><p>blank: ${rb.toFixed(1)} Hz</p></div>
      <div data-tip="Subtract the paired blank: same graph, same seed, no stimulus. What remains is the effect of the stimulus."><span class="n">3</span><h4>stimulus − blank</h4><div class="big">${(rs - rb >= 0 ? "+" : "") + (rs - rb).toFixed(1)} Hz</div><p>this cell’s response</p></div>
      <div data-tip="Plain mean over all readout cells, equal weight per cell. Opposite changes cancel; a loud cell can dominate."><span class="n">4</span><h4>mean over ${ro.length} readouts</h4>${bars(deltas, ro.indexOf(cell))}<div class="big">${m.toFixed(1)} Hz</div><p>one value for this trial</p></div>
      <div data-tip="Repeat with 8 seeds (new noise, same brain) and average. In MaleCNS: 2 seeds per shuffled brain, 32 for the native lesion test."><span class="n">5</span><h4>mean over 8 seeds</h4>${bars(seeds, S.seed)}<div class="big">${H.toFixed(1)} Hz</div><p>one value for this <b>brain</b> (toy H)</p></div>`;
  }

  // ---------- timing demo
  (() => {
    const svg = document.getElementById("timingSvg"), x = t => 150 + t / 1000 * 720;
    const burst = Array.from({length: 12}, (_, k) => 255 + k * 7), spread = Array.from({length: 12}, (_, k) => 280 + k * 60);
    let b = `<rect x="${x(0)}" y="10" width="${x(250) - x(0)}" height="120" fill="${C.paper2}"/>`;
    [["burst at onset", burst, 40], ["spread out", spread, 100]].forEach(([lab, tr, y]) => {
      b += `<text x="0" y="${y + 5}" font-family="IBM Plex Mono" font-size="13" fill="${C.ink2}">${lab}</text>`;
      tr.forEach(t => b += `<line x1="${x(t)}" x2="${x(t)}" y1="${y - 14}" y2="${y + 14}" stroke="${C.native}" stroke-width="2"/>`);
      b += `<text x="880" y="${y + 5}" text-anchor="end" font-family="IBM Plex Mono" font-size="13" fill="${C.ink}">12 spikes → 16.0 Hz</text>`;
    });
    b += `<line x1="${x(250)}" x2="${x(250)}" y1="10" y2="130" stroke="${C.native}"/><text x="${x(250) + 4}" y="145" font-family="IBM Plex Mono" font-size="12" fill="${C.native}">onset</text>`;
    svg.innerHTML = b;
  })();

  // ---------- controls and playback
  const $ = id => document.getElementById(id);
  function refresh() {
    drawRaster(); drawDrive(); drawV();
    $("clockT").innerHTML = `${S.t.toFixed(0)} <small>ms</small>`;
    const ph = $("phase"); ph.textContent = S.t < cfg.onset ? "Warm-up · not scored" : "Stimulus on · counting spikes"; ph.classList.toggle("on", S.t >= cfg.onset);
    const cnt = sim => sim.spikes.filter(([t, i]) => t >= cfg.onset && t <= S.t && net.layer[i] === 3).length;
    $("cntS").innerHTML = `${cnt(S.stim)} <small>stimulus</small>`; $("cntB").innerHTML = `${cnt(S.blank)} <small>blank</small>`;
  }
  let last = 0;
  const tick = now => { if (!S.playing) return; const dt = last ? now - last : 16; last = now; S.t = Math.min(cfg.duration, S.t + dt * 0.125); refresh(); if (S.t >= cfg.duration) { S.playing = false; $("play").textContent = "▶ Play"; } else requestAnimationFrame(tick); };
  $("play").onclick = () => { if (S.t >= cfg.duration) S.t = 0; S.playing = !S.playing; $("play").textContent = S.playing ? "❚❚ Pause" : "▶ Play"; last = 0; if (S.playing) requestAnimationFrame(tick); };
  $("reset").onclick = () => { S.playing = false; S.t = 0; $("play").textContent = "▶ Play"; refresh(); };
  const newTrial = () => { run(); drawPipe(); refresh(); };
  $("seedUp").onclick = () => { S.seed = (S.seed + 1) % 100; $("seedLbl").textContent = "seed " + S.seed; newTrial(); };
  $("seedDown").onclick = () => { S.seed = (S.seed + 99) % 100; $("seedLbl").textContent = "seed " + S.seed; newTrial(); };
  document.querySelectorAll("#taskSeg button").forEach(b => b.onclick = () => {
    document.querySelectorAll("#taskSeg button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); S.task = b.dataset.task; newTrial(); });
  run(); S.t = cfg.duration; drawPipe(); refresh();
  window.ToyNet = {net, mean, drive};
})();
