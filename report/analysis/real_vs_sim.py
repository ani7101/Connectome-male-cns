"""Checks behind the real-versus-simulated appendix of the project report.

Two parts, both on the native MaleCNS graph (no shuffles):

  audit     Transmitter identity and model sign of every cell group named in the appendix, and the
            synapse totals between the mushroom-body groups (KC, MBON, APL, DPM, DANs).
  simulate  Paired stimulus/blank runs with the calibrated drives, measuring quantities that can be
            compared with recordings: giant-fibre (DNp01) spikes per looming trial, the share of
            gamma Kenyon cells that respond to vinegar, MBON responses per cell type after
            gamma-KC lesions (all outputs, only KC->MBON synapses, or all other KC outputs), and how
            far the LC10a courtship signal travels towards DNa02.

  python3 report/analysis/real_vs_sim.py audit    --data-dir input --out report/analysis/out
  python3 report/analysis/real_vs_sim.py simulate --data-dir input --drive-calibration config/malecns_drive_calibration.json \\
          --out report/analysis/out --seeds 8 --n-jobs 6
  python3 report/analysis/real_vs_sim.py mechanism --data-dir input --drive-calibration config/malecns_drive_calibration.json \\
          --out report/analysis/out --seeds 8 --n-jobs 6

  mechanism  Why does silencing gamma KCs raise the mean MBON response? Lesion A with and without
             MBON->MBON synapses, and with DPM treated as inhibitory (it is GABAergic/serotonergic in
             flies but predicted dopaminergic, so excitatory, in MaleCNS); records absolute APL and DPM
             rates and the response of every input type of DNa02 during the courtship drive.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from connectome.data import load_binary_connectome, select_population  # noqa: E402
from connectome.dissociation import DEFAULT_LESIONS, build_lesion_masks  # noqa: E402
from connectome.experiments import EXPERIMENTS, apply_drive_calibration, run_experiment  # noqa: E402
from connectome.wiring import _build_csr, _clone, apply_lesion  # noqa: E402

GROUPS = {  # label -> cell-type regex (MaleCNS type names)
    "gamma KC": r"^KCg(?:-|$)", "all KC": r"^KC", "MBON": r"^MBON", "APL": r"^APL$", "DPM": r"^DPM$",
    "PAM": r"^PAM\d", "PPL1": r"^PPL1\d", "ORN DM1/VA2/vinegar": r"^ORN_vinegar$|^ORN_(?:DM1|VA2)$",
    "ORN V (CO2)": r"^ORN_V$", "V-glomerulus PN": r"^V_ilPN$|^V_l2PN$",
    "LPLC2": r"^LPLC2$", "LC4": r"^LC4$", "DNp01 (giant fibre)": r"^DNp01$", "DNp02/DNp04": r"^DNp0[24]$",
    "LC10a": r"^LC10a$", "pC1": r"^pC1_", "DNa02": r"^DNa02$", "pIP10": r"^pIP10$", "MDN": r"^MDN$",
    "LBL40": r"^LBL40$",
}
NTS = ["unknown", "acetylcholine", "gaba", "glutamate", "dopamine", "serotonin", "octopamine", "histamine"]


def load(data_dir: Path):
    conn = load_binary_connectome(data_dir)
    n = len(conn.neuron_ids)
    nb = (data_dir / "neurons.bin").read_bytes()
    nt = np.frombuffer(nb, dtype=np.uint8, count=n, offset=8 + 30 * n)  # transmitter index into meta["nts"]
    score = np.fromfile(data_dir / "ntsign.bin", dtype=np.float32)
    return conn, nt, score


def audit(args):
    conn, nt, score = load(args.data_dir)
    rows = []
    for label, pat in GROUPS.items():
        m = select_population(conn, pat)
        if not m.any():
            rows.append({"group": label, "n": 0})
            continue
        counts = pd.Series(np.asarray(NTS)[nt[m]]).value_counts()
        rows.append({"group": label, "n": int(m.sum()), "transmitter": counts.index[0],
                     "transmitter_share": float(counts.iloc[0] / m.sum()),
                     "sign_+1": int((conn.signs[m] > 0).sum()), "sign_-1": int((conn.signs[m] < 0).sum()),
                     "sign_0": int((conn.signs[m] == 0).sum()), "mean_sign_score": float(score[m].mean())})
    groups = pd.DataFrame(rows)
    # Transmitter -> model sign over the whole graph.
    tmap = pd.crosstab(pd.Series(np.asarray(NTS)[nt], name="transmitter"), pd.Series(conn.signs, name="model_sign"))
    # Synapse totals between mushroom-body groups (W rows = post, cols = pre; |W| = synapse count).
    names = ["gamma KC", "MBON", "APL", "DPM", "PAM", "PPL1"]
    masks = {k: select_population(conn, GROUPS[k]) for k in names}
    W = conn.W.tocsr()
    flow = []
    for pre in names:
        for post in names:
            sub = W[masks[post]][:, masks[pre]]
            if sub.nnz:
                flow.append({"pre": pre, "post": post, "synapses": float(np.abs(sub.data).sum()),
                             "signed": float(sub.data.sum()), "edges": int(sub.nnz)})
    # MBON types: transmitter, sign and gamma-KC input.
    mbon = masks["MBON"]
    kc_in = np.asarray(np.abs(W[:, masks["gamma KC"]]).sum(axis=1)).ravel()
    mb = pd.DataFrame({"type": conn.cell_types[mbon], "transmitter": np.asarray(NTS)[nt[mbon]],
                       "sign": conn.signs[mbon], "gammaKC_input_synapses": kc_in[mbon]})
    mb = mb.groupby("type").agg(n=("sign", "size"), transmitter=("transmitter", lambda s: s.mode().iat[0]),
                                sign=("sign", "mean"), gammaKC_input=("gammaKC_input_synapses", "sum")).reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    groups.to_csv(args.out / "audit_groups.csv", index=False)
    tmap.to_csv(args.out / "audit_transmitter_sign.csv")
    pd.DataFrame(flow).to_csv(args.out / "audit_mb_flow.csv", index=False)
    mb.sort_values("gammaKC_input", ascending=False).to_csv(args.out / "audit_mbon_types.csv", index=False)
    print(groups.to_string(index=False)); print(tmap); print(pd.DataFrame(flow).to_string(index=False))
    print(mb.sort_values("gammaKC_input", ascending=False).head(25).to_string(index=False))


# ------------------------------------------------------------------------------------------- simulate
_STATE = {}


def _init(data_dir, calib):
    if calib:
        apply_drive_calibration(json.loads(Path(calib).read_text())["drive_amps"])
    conn = load_binary_connectome(Path(data_dir))
    tasks = ("vinegar", "looming_threat", "female_fly")
    readout = np.logical_or.reduce([select_population(conn, EXPERIMENTS[t].readout_pattern) for t in tasks])
    masks = build_lesion_masks(conn, DEFAULT_LESIONS, seed=20261213, protect=readout)
    kc, mbon = select_population(conn, GROUPS["gamma KC"]), select_population(conn, GROUPS["MBON"])
    coo = conn.W.tocoo()
    from_kc = kc[coo.col]
    to_mbon = mbon[coo.row]
    def cut(keep):
        return _clone(conn, _build_csr(conn.W.shape[0], coo.row[keep], coo.col[keep], coo.data[keep], conn.W.dtype), {})
    _STATE.update(conn=conn, conds={
        "intact": conn,
        "A: all gamma-KC outputs": apply_lesion(conn, masks["A"], "outgoing"),
        "A_ctrl: matched control": apply_lesion(conn, masks["A_ctrl"], "outgoing"),
        "KC->MBON synapses only": cut(~(from_kc & to_mbon)),
        "all other KC outputs": cut(~(from_kc & ~to_mbon)),
    })


def _job(item):
    task, cond, seed = item
    conn = _STATE["conds"][cond]
    res = run_experiment(conn, task, seed)
    stim, blank = res.stimulus, res.blank
    n_bins = stim.counts.shape[0]
    t0 = int(round(stim.onset_ms / stim.bin_ms))
    win = slice(n_bins - int(round(750 / stim.bin_ms)), n_bins)  # the scored last 750 ms
    spikes_stim = np.asarray(stim.counts[win].sum(axis=0)).ravel()
    spikes_blank = np.asarray(blank.counts[win].sum(axis=0)).ravel()
    out = {"task": task, "condition": cond, "seed": seed, "delta": res.delta_rates_hz.astype(np.float32),
           "spikes_stim": spikes_stim.astype(np.int32), "spikes_blank": spikes_blank.astype(np.int32),
           "time_course": np.asarray(stim.counts[:, :].sum(axis=1)).ravel()[:0]}
    return out


_MSTATE = {}


def _minit(data_dir, calib):
    if calib:
        apply_drive_calibration(json.loads(Path(calib).read_text())["drive_amps"])
    conn = load_binary_connectome(Path(data_dir))
    tasks = ("vinegar", "looming_threat", "female_fly")
    readout = np.logical_or.reduce([select_population(conn, EXPERIMENTS[t].readout_pattern) for t in tasks])
    masks = build_lesion_masks(conn, DEFAULT_LESIONS, seed=20261213, protect=readout)
    mbon, dpm = select_population(conn, GROUPS["MBON"]), select_population(conn, GROUPS["DPM"])
    coo = conn.W.tocoo()
    n = conn.W.shape[0]
    def edit(c, keep=None, flip=None):
        co = c.W.tocoo()
        k = np.ones(co.nnz, bool) if keep is None else keep(co)
        data = co.data.copy()
        if flip is not None:
            data[flip[co.col]] = -np.abs(data[flip[co.col]])
        return _clone(c, _build_csr(n, co.row[k], co.col[k], data[k], c.W.dtype), {})
    no_mm = lambda co: ~(mbon[co.row] & mbon[co.col])
    lesA = apply_lesion(conn, masks["A"], "outgoing")
    _MSTATE.update(conn=conn, conds={
        "intact": conn, "A": lesA,
        "intact, no MBON->MBON": edit(conn, keep=no_mm), "A, no MBON->MBON": edit(lesA, keep=no_mm),
        "intact, DPM inhibitory": edit(conn, flip=dpm), "A, DPM inhibitory": edit(lesA, flip=dpm),
    })


def _mjob(item):
    task, cond, seed = item
    res = run_experiment(_MSTATE["conds"][cond], task, seed)
    return {"task": task, "condition": cond, "seed": seed, "delta": res.delta_rates_hz.astype(np.float32),
            "stim": res.stimulus.rates_hz.astype(np.float32), "blank": res.blank.rates_hz.astype(np.float32)}


def mechanism(args):
    _minit(args.data_dir, args.drive_calibration)
    conn = _MSTATE["conn"]
    items = [("vinegar", c, s) for c in _MSTATE["conds"] for s in range(args.seeds)]
    items += [("female_fly", "intact", s) for s in range(args.seeds)]
    with ProcessPoolExecutor(args.n_jobs, initializer=_minit, initargs=(args.data_dir, args.drive_calibration)) as ex:
        res = list(ex.map(_mjob, items))
    sel = {k: select_population(conn, GROUPS[k]) for k in ("MBON", "APL", "DPM", "gamma KC", "PPL1")}
    rows, per = [], []
    for r in res:
        if r["task"] != "vinegar":
            continue
        row = {"condition": r["condition"], "seed": r["seed"]}
        for k, m in sel.items():
            row[f"dHz:{k}"] = float(r["delta"][m].mean())
            row[f"blank Hz:{k}"] = float(r["blank"][m].mean())
            row[f"stim Hz:{k}"] = float(r["stim"][m].mean())
        rows.append(row)
        for t, v in pd.Series(r["delta"][sel["MBON"]]).groupby(conn.cell_types[sel["MBON"]]):
            per.append({"condition": r["condition"], "seed": r["seed"], "type": t, "dHz": float(v.mean())})
    # DNa02 inputs during the courtship drive.
    W = conn.W.tocsr()
    dna = conn.cell_types == "DNa02"
    inp = pd.Series(np.asarray(W[dna].toarray()).sum(axis=0)).groupby(conn.cell_types).sum()
    top = inp.abs().sort_values(ascending=False).head(15).index
    relay = []
    for r in res:
        if r["task"] == "female_fly":
            for t in top:
                m = conn.cell_types == t
                relay.append({"seed": r["seed"], "type": t, "signed_synapses_to_DNa02": float(inp[t]),
                              "dHz": float(r["delta"][m].mean()), "stim_Hz": float(r["stim"][m].mean())})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "mech_summary.csv", index=False)
    pd.DataFrame(per).to_csv(args.out / "mech_mbon_types.csv", index=False)
    pd.DataFrame(relay).to_csv(args.out / "mech_dna02_inputs.csv", index=False)
    print(pd.DataFrame(rows).groupby("condition").mean(numeric_only=True).T.round(2).to_string())
    print(pd.DataFrame(relay).groupby("type").mean(numeric_only=True).round(2).sort_values("signed_synapses_to_DNa02").to_string())


def rates(args):
    """Whole-brain firing regime: blank (spontaneous) and stimulus rates per superclass, 4 seeds."""
    _init(args.data_dir, args.drive_calibration)
    conn = _STATE["conn"]
    rows = []
    for seed in range(args.seeds):
        res = run_experiment(conn, "vinegar", seed)
        b = res.blank.rates_hz
        for sc in np.unique(conn.regions):
            m = conn.regions == sc
            rows.append({"seed": seed, "superclass": sc, "n": int(m.sum()), "mean_Hz": float(b[m].mean()),
                         "median_Hz": float(np.median(b[m])), "share_silent": float((b[m] < 0.5).mean()),
                         "share_above_100Hz": float((b[m] > 100).mean()), "share_at_ceiling": float((b[m] >= 390).mean())})
        rows.append({"seed": seed, "superclass": "ALL", "n": len(b), "mean_Hz": float(b.mean()), "median_Hz": float(np.median(b)),
                     "share_silent": float((b < 0.5).mean()), "share_above_100Hz": float((b > 100).mean()),
                     "share_at_ceiling": float((b >= 390).mean())})
        for k, pat in GROUPS.items():
            m = select_population(conn, pat)
            if m.any():
                rows.append({"seed": seed, "superclass": f"group: {k}", "n": int(m.sum()), "mean_Hz": float(b[m].mean()),
                             "median_Hz": float(np.median(b[m])), "share_silent": float((b[m] < 0.5).mean()),
                             "share_above_100Hz": float((b[m] > 100).mean()), "share_at_ceiling": float((b[m] >= 390).mean())})
    df = pd.DataFrame(rows).groupby("superclass").mean(numeric_only=True).drop(columns="seed")
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "baseline_rates.csv")
    print(df.round(3).to_string())


def simulate(args):
    _init(args.data_dir, args.drive_calibration)
    conn = _STATE["conn"]
    items = [("looming_threat", "intact", s) for s in range(args.seeds)]
    items += [("vinegar", c, s) for c in _STATE["conds"] for s in range(args.seeds)]
    items += [("female_fly", "intact", s) for s in range(args.seeds)]
    with ProcessPoolExecutor(args.n_jobs, initializer=_init, initargs=(args.data_dir, args.drive_calibration)) as ex:
        res = list(ex.map(_job, items))
    sel = {k: select_population(conn, p) for k, p in GROUPS.items()}
    rows = []
    for r in res:
        d, ss, sb = r["delta"], r["spikes_stim"], r["spikes_blank"]
        row = {"task": r["task"], "condition": r["condition"], "seed": r["seed"]}
        for k, m in sel.items():
            if m.any():
                row[f"dHz:{k}"] = float(d[m].mean())
        g = sel["DNp01 (giant fibre)"]
        row["GF extra spikes per neuron"] = float((ss[g] - sb[g]).mean())
        row["GF stimulus spikes per neuron"] = float(ss[g].mean())
        kc = sel["gamma KC"]
        for thr in (1, 2, 5):
            row[f"gammaKC responding (dHz>{thr})"] = float((d[kc] > thr).mean())
        row["gammaKC any extra spike"] = float(((ss[kc] - sb[kc]) > 0).mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    # MBON responses per cell type under every vinegar condition.
    mtypes = conn.cell_types[sel["MBON"]]
    per = []
    for r in res:
        if r["task"] != "vinegar":
            continue
        d = r["delta"][sel["MBON"]]
        for t, v in pd.Series(d).groupby(mtypes):
            per.append({"condition": r["condition"], "seed": r["seed"], "type": t, "dHz": float(v.mean())})
    # Courtship relay: mean response of the strongest LC10a target types.
    W = conn.W.tocsr()
    lc = sel["LC10a"]
    out_syn = np.asarray(np.abs(W[:, lc]).sum(axis=1)).ravel()
    targets = pd.Series(out_syn).groupby(conn.cell_types).sum().sort_values(ascending=False).head(12)
    relay = []
    for r in res:
        if r["task"] != "female_fly":
            continue
        for t in list(targets.index) + ["DNa02", "LC10a"]:
            m = conn.cell_types == t
            relay.append({"seed": r["seed"], "type": t, "dHz": float(r["delta"][m].mean()),
                          "LC10a_synapses_in": float(out_syn[m].sum())})
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "sim_summary.csv", index=False)
    pd.DataFrame(per).to_csv(args.out / "sim_mbon_types.csv", index=False)
    pd.DataFrame(relay).to_csv(args.out / "sim_courtship_relay.csv", index=False)
    print(df.groupby(["task", "condition"]).mean(numeric_only=True).T.to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "simulate", "mechanism", "rates"):
        s = sub.add_parser(name)
        s.add_argument("--data-dir", type=Path, required=True)
        s.add_argument("--out", type=Path, default=Path("report/analysis/out"))
        if name in ("simulate", "mechanism", "rates"):
            s.add_argument("--drive-calibration", type=Path, required=True)
            s.add_argument("--seeds", type=int, default=8)
            s.add_argument("--n-jobs", type=int, default=6)
    args = p.parse_args()
    {"audit": audit, "simulate": simulate, "mechanism": mechanism, "rates": rates}[args.cmd](args)


if __name__ == "__main__":
    main()
