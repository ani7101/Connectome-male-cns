// Sections 4-7: rank test, activity guard, lesions and NMF. MaleCNS numbers come from
// presentation/results-data.js; the NMF component table and R1-R2 values come from
// outputs/power-study/data/confirm-h1 (nmf_components.csv, latent_separability.csv, report.json).
(() => {
  const R = results, T = window.Tip, {net, mean, drive} = window.ToyNet, L = LIF;
  const C = {native: "#c8402a", ink: "#17150f", ink2: "#4a463c", ink3: "#8a8474", null: "#2f6f6a", nullSoft: "#a9c6c2", warn: "#b07d1f", rule: "#d6cfbf", paper2: "#ece7db", grey: "#b5ae9e"};
  const $ = id => document.getElementById(id), nf = x => x.toLocaleString("en-US");
  const txt = (x, y, s, a = "") => `<text x="${x}" y="${y}" font-family="IBM Plex Mono" font-size="12" fill="${C.ink2}" ${a}>${s}</text>`;
  const RUNG = {rung3_degree_strength_swap: "R3 · keeps degrees", rung4_region_swap: "R4 · keeps region matrix", rung5_spatial_swap: "R5 · keeps wiring length"};

  // ---------- 0. superclass sizes (MaleCNS)
  (() => {
    const SC = [["ol_intrinsic", 89390, "Inside the optic lobe: visual processing"], ["cb_intrinsic", 32160, "Inside the central brain. Includes γ Kenyon cells, MBONs and pC1."], ["vnc_intrinsic", 13151, "Inside the ventral nerve cord"],
      ["visual_projection", 9201, "Optic lobe → central brain. Includes LPLC2, LC4 and LC10a, the looming and courtship inputs.", 1], ["vnc_sensory", 6365, "Sensory input to the nerve cord: legs, wings, touch"],
      ["cb_sensory", 4868, "Sensory input to the brain. Includes the vinegar olfactory receptor neurons.", 1], ["ol_sensory", 4114, "Photoreceptors"], ["ascending_neuron", 1846, "Nerve cord → brain"],
      ["descending_neuron", 1314, "Brain → nerve cord commands. Includes DNp01, DNa02 and pIP10, the looming and courtship readouts.", 1], ["18 smaller groups", 2713, "vnc_motor 708, visual_centrifugal 563, sensory_ascending 537, unknown 516, cb_motor 107, vnc_efferent 94, cb_endocrine 72, ENS 47 and 10 groups under 25 cells. Groups under 200 cells are skipped by the activity guard."]];
    document.getElementById("scBars").innerHTML = `<div class="lbl">neurons per superclass · red = contains task inputs or readouts</div>` + SC.map(([n, v, t, h]) =>
      `<div class="bar${h ? " hl" : ""}" data-tip="<b>${n}</b>: ${v.toLocaleString("en-US")} neurons. ${t}"><span>${n}</span><i style="width:${Math.max(.6, v / 89390 * 100)}%"></i><span>${v.toLocaleString("en-US")}</span></div>`).join("");
  })();

  // ---------- 4. rank test: refill the real histogram draw by draw
  const RK = {r: "rung3_degree_strength_swap", m: "H1", order: [], n: 0};
  function setup() {
    const h = R.hists[RK.m][RK.r], items = [];
    h.counts.forEach((c, b) => { for (let j = 0; j < c; j++) items.push({b, above: false}); });
    // flag exactly h.above items, from the highest bins down, as >= native
    for (let k = items.length - 1, left = h.above; left > 0 && k >= 0; k--, left--) items[k].above = true;
    const r = LIF.rng(17); for (let i = items.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [items[i], items[j]] = [items[j], items[i]]; }
    RK.order = items; RK.n = 500; drawRank();
  }
  function drawRank() {
    const h = R.hists[RK.m][RK.r], W = 760, Lm = 40, Rm = 740, Tm = 56, B = 250, unit = RK.m === "H1" ? " Hz" : "";
    const lo = Math.min(h.edges[0], h.native), hi = Math.max(h.edges.at(-1), h.native * 1.02), x = v => Lm + (v - lo) / (hi - lo) * (Rm - Lm);
    const counts = new Array(h.counts.length).fill(0); let above = 0;
    for (let i = 0; i < RK.n; i++) { counts[RK.order[i].b]++; if (RK.order[i].above) above++; }
    const ymax = Math.sqrt(Math.max(...h.counts)), y = c => B - Math.sqrt(c) / ymax * (B - Tm);
    let b = counts.map((c, i) => c ? `<rect x="${x(h.edges[i])}" y="${y(c)}" width="${Math.max(1, x(h.edges[i + 1]) - x(h.edges[i]) - 1)}" height="${B - y(c)}" fill="${C.nullSoft}" data-tip="${c} shuffled brains scored ${h.edges[i].toFixed(RK.m === "H1" ? 2 : 3)}–${h.edges[i + 1].toFixed(RK.m === "H1" ? 2 : 3)}${unit}"/>` : "").join("");
    b += `<line x1="${Lm}" x2="${Rm}" y1="${B}" y2="${B}" stroke="${C.ink}"/>`;
    b += `<line x1="${x(h.native)}" x2="${x(h.native)}" y1="${Tm - 10}" y2="${B}" stroke="${C.native}" stroke-width="2.5" data-tip="The native brain: ${h.native.toFixed(RK.m === "H1" ? 2 : 3)}${unit}. Shuffles to its right score at least as high."/>`;
    b += `<text x="${x(h.native) + (x(h.native) > 600 ? -6 : 6)}" y="${Tm - 14}" font-family="IBM Plex Mono" font-size="13" fill="${C.native}" ${x(h.native) > 600 ? 'text-anchor="end"' : ""}>native ${h.native.toFixed(RK.m === "H1" ? 2 : 3)}</text>`;
    b += txt(Lm, B + 20, lo.toFixed(2)) + txt(Rm, B + 20, h.edges.at(-1).toFixed(2) + unit, `text-anchor="end"`) + txt(Lm, 14, RUNG[RK.r] + " · square-root count axis");
    $("rankSvg").innerHTML = b;
    $("nDrawn").textContent = nf(RK.n);
    $("nAbove").textContent = RK.n ? `${nf(above)} (${(100 * above / RK.n).toFixed(above && above / RK.n < .01 ? 2 : 1)}%)` : "–";
    $("pVal").textContent = RK.n ? ((1 + above) / (1 + RK.n)).toPrecision(2) : "–";
  }
  const seg = (id, key) => document.querySelectorAll(`#${id} button`).forEach(btn => btn.onclick = () => {
    document.querySelectorAll(`#${id} button`).forEach(x => x.setAttribute("aria-pressed", String(x === btn))); RK[key] = btn.dataset[key]; setup(); });
  seg("rungSeg", "r"); seg("measSeg", "m");
  $("drawBtn").onclick = () => { RK.n = Math.min(RK.order.length, RK.n + 500); drawRank(); };
  $("drawAll").onclick = () => { RK.n = RK.order.length; drawRank(); };
  setup();

  // ---------- 5. activity guard (confirmatory run A: failed draws per rung)
  (() => {
    const rows = [["R1", 0, "Weights on random pairs: firing runs away in every brain."], ["R2", 0, "Sign-preserving shuffle: still runs away in every brain."], ["R3", 5000, "Degrees and strengths kept: every brain stays in range."], ["R4", 5000, "Every brain valid."], ["R5", 5000, "Every brain valid."]];
    let b = txt(0, 14, "valid shuffled brains out of 5,000 (confirmatory run) · native: 480 of 480 trials valid");
    rows.forEach(([r, v, tip], i) => {
      const y = 34 + i * 30, w = v / 5000 * 700;
      b += `<g data-tip="<b>${r}</b>: ${nf(v)} / 5,000 valid. ${tip}${v ? "" : " Invalid brains count against the native brain (p = 1)."}">` +
        `<text x="0" y="${y + 15}" font-family="IBM Plex Sans" font-size="14" font-weight="600" fill="${C.ink}">${r}</text>` +
        `<rect x="40" y="${y}" width="700" height="20" rx="3" fill="${C.paper2}"/>` + (v ? `<rect x="40" y="${y}" width="${w}" height="20" rx="3" fill="${C.null}"/>` : "") +
        txt(750, y + 15, v ? "5,000 valid" : "0 valid · runaway", `style="fill:${v ? C.null : C.native}"`) + `</g>`;
    });
    $("guardSvg").innerHTML = b;
  })();

  // ---------- 6a. toy lesion
  $("lesRun").onclick = () => {
    const relayA = net.layer.map((l, i) => l === 1 ? i : -1).filter(i => i >= 0);
    const fromInputs = i => net.edges.filter(([a, b]) => b === i && net.layer[a] === 0).reduce((s, e) => s + e[2], 0);
    const target = new Set(relayA.slice().sort((a, b) => fromInputs(b) - fromInputs(a)).slice(0, 8));
    const r = LIF.rng(5), pool = relayA.filter(i => !target.has(i)); for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
    const ctrl = new Set(pool.slice(0, 8)), ro = net.readouts;
    const resp = (cut, sd) => { const a = L.simulate(net, drive(), sd, [], cut), b = L.simulate(net, null, sd, [], cut); return mean(ro.map(i => a.rates[i] - b.rates[i])); };
    const seeds = [0, 1, 2, 3, 4, 5].map(sd => { const I = resp(null, sd), Le = resp(target, sd), Co = resp(ctrl, sd); return {I, d: I - Le, dc: I - Co}; });
    const I = mean(seeds.map(s => s.I)), d = mean(seeds.map(s => s.d)), dc = mean(seeds.map(s => s.dc)), dp = d - dc;
    const bar = (lab, v, col, tip) => { const w = Math.max(2, Math.abs(v) / Math.max(I, 1) * 220); return `<div data-tip="${tip}" style="display:grid;grid-template-columns:150px 1fr;align-items:center;gap:8px;margin:6px 0;font-size:13.5px"><span>${lab}</span><span><span style="display:inline-block;height:14px;width:${w}px;background:${col};vertical-align:middle;border-radius:2px"></span> <b style="font-family:IBM Plex Mono">${v >= 0 ? "" : "−"}${Math.abs(v).toFixed(1)} Hz</b></span></div>`; };
    $("lesOut").innerHTML = bar("intact response", I, C.ink, "Readout response with nothing removed (mean of 6 seeds).") +
      bar("deficit d, lesion", d, C.native, "Intact − lesioned, same seed and noise. How much the targeted lesion reduced the response.") +
      bar("deficit, control", dc, C.grey, "Intact − control lesion: 8 random relay cells. Even random cells carry some of the signal.") +
      bar("specific deficit d′", dp, C.warn, "d′ = d − d(control): the damage beyond a random lesion of the same size. This is what enters the DDI.") +
      `<p class="small" style="margin:6px 0 0">The control also hurts, because any 8 relay cells carry some of the signal. Only the difference, d′, is attributed to the targeted cells.</p>`;
  };

  $("lesRun").click();

  // ---------- 6b. MaleCNS lesion 2x2 and DDI
  (() => {
    const s = R.native.summary, f = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
    const cell = (k, own, desc) => `<div class="${own ? "own" : ""}" data-tip="${desc}<br>d′ = ${f(s[k].mean)} Hz, 95% CI ${s[k].lo.toFixed(2)} to ${s[k].hi.toFixed(2)}">${f(s[k].mean)}</div>`;
    $("lesGrid").innerHTML = `<div class="h"></div><div class="h">Vinegar</div><div class="h">Looming</div>
      <div class="h rowh" data-tip="Outgoing synapses of all 1,557 γ Kenyon cells removed. Expected to hit vinegar.">Lesion A · γ KC</div>${cell("A_vinegar", true, "Own task. Negative: removing γ Kenyon-cell output <b>raised</b> the MBON vinegar response, traced to DPM's wrong (excitatory) sign in the model.")}${cell("A_looming_threat", false, "Other task: a small rise in the looming response.")}
      <div class="h rowh" data-tip="Outgoing synapses of the 311 LPLC2 + LC4 cells removed: the looming inputs themselves.">Lesion B · LPLC2+LC4</div>${cell("B_vinegar", false, "Other task: untouched, as hoped.")}${cell("B_looming_threat", true, "Own task: the looming response is removed. Expected by construction, since these are the looming inputs.")}`;
    const a1 = s.A_vinegar.mean, a2 = s.A_looming_threat.mean, b1 = s.B_looming_threat.mean, b2 = s.B_vinegar.mean;
    $("ddiF").innerHTML = `DDI = [d′(A,vin) − d′(A,loom)] + [d′(B,loom) − d′(B,vin)]<br>&nbsp;&nbsp;&nbsp; = [${f(a1)} − (${f(a2)})] + [${f(b1)} − (${f(b2)})]<br>&nbsp;&nbsp;&nbsp; = <span class="hl">${(a1 - a2).toFixed(2)}</span> + <span class="hl">${(b1 - b2).toFixed(2)}</span> = <span class="hl">${(a1 - a2 + b1 - b2).toFixed(2)} Hz</span>`;
    $("ddiChecks").innerHTML = `<p class="check"><span class="ok">✓</span> DDI &gt; 0 across 32 seeds: sign-flip p = 10⁻⁴</p>
      <p class="check"><span class="ok">✓</span> Lesion B reduces its own task (looming)</p>
      <p class="check"><span class="no">✗</span> Lesion A reduces its own task (vinegar): it <em>raises</em> it</p>
      <p class="check"><b>→ single dissociation.</b> The large DDI comes almost entirely from lesion B. <span class="term" data-tip="Ranking this DDI among shuffled brains was significant at R5 in one run but not in the confirmatory rerun, because the result depends on the hub graph the shuffles start from.">Against shuffles</span> it did not replicate.</p>`;
  })();

  // ---------- 7. NMF
  const COMP = [["courtship", "AOTU019+ · AOTU023+ · TuTuA_2+ · AOTU025+ · AOTU014+"], ["vinegar", "VA2_adPN+ · DM1_lPN+ · lLN2T_d+ · LHCENT12_b+ · LHPD3a2_c+"],
    ["looming", "PVLP069+ · PVLP011+ · AVLP531+ · DNpe056+ · AVLP079−"], ["courtship", "TuTuA_2+ · AOTU014+ · AOTU041+ · AOTU063_b+ · PS300+"],
    ["drift", "INXXX167− · MNad57− · INXXX385− · INXXX077− · EN00B027−"], ["drift", "INXXX167+ · MNad57+ · INXXX385+ · INXXX077+ · EN00B027+"],
    ["drift", "GNG117+ · DNge022+ · GNG153+ · GNG031+ · GNG281+"], ["vinegar", "VA2_adPN+ · DM1_lPN+ · lLN2T_c+ · LHPD3a2_c+ · CB1247+"],
    ["drift", "GNG117− · DNge022− · GNG153− · GNG031− · GNG281−"], ["drift", "INXXX137− · INXXX181− · MNad64− · EN00B020− · EN00B010−"],
    ["drift", "INXXX137+ · INXXX181+ · MNad64+ · EN00B020+ · EN00B010+"], ["looming", "PVLP069+ · PVLP011+ · CB2323+ · AVLP710m+ · CB3488+"]];
  const TAGC = {courtship: "#7a5ea8", vinegar: C.null, looming: C.native, drift: C.grey};
  const TAGT = {courtship: "Courtship: the LC10a → anterior optic tubercle relay.", vinegar: "Vinegar: projection neurons of the stimulated glomeruli and the lateral horn.",
    looming: "Looming: ventrolateral protocerebrum downstream of LPLC2.", drift: "Comes in mirror pairs (the same types rising in one component and falling in its twin). Most likely activity drifting up or down between simulations rather than a task signal: an interpretation, not tested."};
  $("compTable").innerHTML = `<tr><th>#</th><th>Reading</th><th>Top cell types (+ rose, − fell)</th></tr>` +
    COMP.map(([t, f], i) => `<tr><td>${i}</td><td><span class="tag" style="background:${TAGC[t]}" data-tip="${TAGT[t]}">${t}</span></td><td style="font-family:IBM Plex Mono;font-size:12px">${f}</td></tr>`).join("");

  function drawCos() {
    const s = +$("shareR").value / 100, tasks = ["looming", "vinegar", "courtship"];
    const vec = i => [0, 1, 2].map(j => (1 - s) * (i === j ? 1 : 0) + s / 3 * 3 * .5);
    const V = tasks.map((_, i) => vec(i)), cos = (a, b) => a.reduce((x, v, k) => x + v * b[k], 0) / Math.hypot(...a) / Math.hypot(...b);
    const S = mean([[0, 1], [0, 2], [1, 2]].map(([a, b]) => 1 - cos(V[a], V[b])));
    let b = txt(0, 14, "loadings on the looming / vinegar / courtship components");
    tasks.forEach((t, i) => {
      const x0 = 20 + i * 150;
      b += `<text x="${x0}" y="205" font-family="IBM Plex Sans" font-size="13" font-weight="600" fill="${C.ink}">${t} task</text>`;
      V[i].forEach((v, j) => { const h = v * 150; b += `<rect x="${x0 + j * 36}" y="${185 - h}" width="30" height="${h}" fill="${TAGC[tasks[j]]}" data-tip="${t} task: loading ${v.toFixed(2)} on the ${tasks[j]} component"/>`; });
    });
    $("cosSvg").innerHTML = b;
    $("sVal").innerHTML = `S = ${S.toFixed(3)} <small>${S > .9 ? "tasks use nearly separate patterns (native MaleCNS: 0.994)" : S > .5 ? "partly shared patterns" : "mostly the same pattern"}</small>`;
  }
  $("shareR").oninput = drawCos; drawCos();

  (() => {
    const H = R.hists.separability, rows = [["R1", .024, "invalid"], ["R2", .027, "invalid"], ["R3", H.rung3_degree_strength_swap.mean], ["R4", H.rung4_region_swap.mean], ["R5", H.rung5_spatial_swap.mean], ["native", H.rung3_degree_strength_swap.native]];
    const tips = {R1: "Runaway activity: every stimulus gives the same saturated pattern, and the responses are about 8% of normal size, so all brains are invalid.", R2: "Same as R1.",
      R3: "Mean of 5,000 shuffles. Native beats all but 5.", R4: "Mean of 5,000 shuffles. 94 reach native: not significant.", R5: "Mean of 5,000 shuffles. 547 reach native: not significant.", native: "The native brain."};
    let b = txt(0, 14, "mean task separation S per rung, MaleCNS");
    rows.forEach(([r, v, inv], i) => { const y = 26 + i * 23, w = v * 330;
      b += `<g data-tip="<b>${r}</b>: S = ${v.toFixed(3)}. ${tips[r]}"><text x="0" y="${y + 13}" font-family="IBM Plex Sans" font-size="13" font-weight="600" fill="${C.ink}">${r}</text><rect x="60" y="${y}" width="${Math.max(2, w)}" height="16" rx="2" fill="${r === "native" ? C.native : inv ? C.grey : C.null}"/>${txt(66 + Math.max(2, w), y + 13, v.toFixed(3) + (inv ? " · invalid" : ""))}</g>`; });
    $("sRungs").innerHTML = b;
  })();
})();
