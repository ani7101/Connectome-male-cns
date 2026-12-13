"""Standalone unit tests for src/connectome/sim.py (Layer 2A)."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from connectome.sim import SimConfig, rush_hour_check, simulate
from connectome.types import Connectome, SimResult


def _make_sim_connectome(n_per_region: int = 8, seed: int = 0) -> Connectome:
    """Build a small standalone multi-region Connectome using only Layer 0 types."""
    rng = np.random.default_rng(seed)
    n = 3 * n_per_region
    regions = np.array(["AL"] * n_per_region + ["MB"] * n_per_region + ["LH"] * n_per_region, dtype=str)
    signs = np.array([1 if i % 4 != 3 else -1 for i in range(n)], dtype=np.int8)
    cell_types = np.array([f"T_{regions[i]}_{'E' if signs[i] > 0 else 'I'}" for i in range(n)], dtype=str)
    neuron_ids = np.arange(100, 100 + n, dtype=np.int64)
    sides = np.array(["L" if i % 2 == 0 else "R" for i in range(n)], dtype=str)
    rows, cols, vals = [], [], []
    for pre in range(n):
        targets = rng.choice(n, size=max(2, n // 5), replace=False)
        for post in targets:
            if post != pre:
                rows.append(int(post))
                cols.append(int(pre))
                vals.append(float(signs[pre]) * float(rng.uniform(4.0, 12.0)))
    W = scipy.sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n, n))
    return Connectome(
        W=W,
        neuron_ids=neuron_ids,
        signs=signs,
        regions=regions,
        cell_types=cell_types,
        sides=sides,
        meta={"source": "test_sim"},
    )


def test_layer2a_boundary_and_no_reference_imports() -> None:
    sim_path = Path(__file__).resolve().parents[1] / "src" / "connectome" / "sim.py"
    tree = ast.parse(sim_path.read_text())
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    connectome_imports = [m for m in imported_modules if m.startswith("connectome")]
    assert connectome_imports == ["connectome.types"]
    assert not any("reference" in m for m in imported_modules)

    # Confirm sim.py imports only Connectome and SimResult from connectome.types
    type_imports = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "connectome.types"
        for alias in node.names
    ]
    assert set(type_imports) == {"Connectome", "SimResult"}


def test_determinism_seed_variation_and_immutability() -> None:
    conn = _make_sim_connectome(8, seed=1)
    w_before = conn.W.toarray().copy()
    cfg = SimConfig(duration_ms=200.0, onset_ms=50.0, bin_ms=50.0)

    r1 = simulate(conn, cfg=cfg, seed=42)
    r2 = simulate(conn, cfg=cfg, seed=42)
    r3 = simulate(conn, cfg=cfg, seed=99)

    assert np.array_equal(r1.counts.toarray(), r2.counts.toarray())
    assert np.array_equal(r1.rates_hz, r2.rates_hz)
    assert not np.array_equal(r1.counts.toarray(), r3.counts.toarray())
    assert np.array_equal(conn.W.toarray(), w_before)

    with pytest.raises(ValueError):
        r1.rates_hz[0] = 123.0
    with pytest.raises(AttributeError):
        r1.dt_ms = 1.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        r1.counts[0, 0] = 5
    with pytest.raises(TypeError):
        r1.meta["mutated"] = True


def test_excitatory_drive_and_rhythm_drive_increase_rates() -> None:
    conn = _make_sim_connectome(6, seed=2)
    n = len(conn.neuron_ids)
    cfg = SimConfig(duration_ms=300.0, onset_ms=100.0, bin_ms=50.0, noise_std=0.2, bg_rate_hz=5.0)
    al_mask = conn.regions == "AL"

    blank = simulate(conn, cfg=cfg, seed=7)

    def stim_drive(t_ms: float, c: Connectome) -> np.ndarray:
        out = np.zeros(len(c.neuron_ids), dtype=np.float64)
        if t_ms >= 100.0:
            out[c.regions == "AL"] = 14.0
        return out

    def osc_drive(t_ms: float, c: Connectome) -> np.ndarray:
        out = np.zeros(len(c.neuron_ids), dtype=np.float64)
        if t_ms >= 100.0 and np.sin(2.0 * np.pi * t_ms / 100.0) > 0.0:
            out[c.regions == "MB"] = 12.0
        return out

    driven = simulate(conn, drive_fn=stim_drive, cfg=cfg, seed=7)
    rhythm = simulate(conn, drive_fn=stim_drive, rhythm_drive=osc_drive, cfg=cfg, seed=7)

    assert driven.rates_hz[al_mask].mean() > blank.rates_hz[al_mask].mean() + 20.0
    assert driven.rates_hz[~al_mask].mean() >= blank.rates_hz[~al_mask].mean()
    mb_mask = conn.regions == "MB"
    assert rhythm.rates_hz[mb_mask].mean() > driven.rates_hz[mb_mask].mean() + 5.0
    assert rhythm.counts.shape == (6, n)


def test_inh_gain_suppresses_postsynaptic_target() -> None:
    # Neuron 0 (inhibitory) -> Neuron 1 (excitatory target)
    W = scipy.sparse.csr_matrix(np.array([[0.0, 0.0], [-25.0, 0.0]], dtype=np.float32))
    conn = Connectome(
        W=W,
        neuron_ids=np.array([1, 2], dtype=np.int64),
        signs=np.array([-1, 1], dtype=np.int8),
        regions=np.array(["AL", "MB"], dtype=str),
        cell_types=np.array(["LN", "PN"], dtype=str),
    )

    def drive(t_ms: float, c: Connectome) -> np.ndarray:
        return np.array([25.0, 14.0], dtype=np.float64)

    r_no_inh = simulate(conn, drive_fn=drive, cfg=SimConfig(duration_ms=400.0, onset_ms=0.0, inh_gain=0.0, noise_std=0.0, bg_rate_hz=0.0), seed=0)
    r_mid_inh = simulate(conn, drive_fn=drive, cfg=SimConfig(duration_ms=400.0, onset_ms=0.0, inh_gain=1.0, noise_std=0.0, bg_rate_hz=0.0), seed=0)
    r_high_inh = simulate(conn, drive_fn=drive, cfg=SimConfig(duration_ms=400.0, onset_ms=0.0, inh_gain=4.0, noise_std=0.0, bg_rate_hz=0.0), seed=0)

    assert r_no_inh.rates_hz[1] > r_mid_inh.rates_hz[1] > r_high_inh.rates_hz[1]


def test_refractory_cap_and_adaptation() -> None:
    W = scipy.sparse.csr_matrix((1, 1), dtype=np.float32)
    conn = Connectome(
        W=W,
        neuron_ids=np.array([1], dtype=np.int64),
        signs=np.array([1], dtype=np.int8),
        regions=np.array(["AL"], dtype=str),
        cell_types=np.array(["PN"], dtype=str),
    )
    strong_drive = lambda t, c: np.array([60.0], dtype=np.float64)

    cfg_ref = SimConfig(duration_ms=500.0, onset_ms=0.0, t_ref_ms=10.0, noise_std=0.0, bg_rate_hz=0.0)
    res_ref = simulate(conn, drive_fn=strong_drive, cfg=cfg_ref, seed=0)
    assert res_ref.rates_hz[0] <= 1000.0 / cfg_ref.t_ref_ms

    cfg_no_adapt = SimConfig(duration_ms=500.0, onset_ms=0.0, adapt_inc=0.0, noise_std=0.0, bg_rate_hz=0.0)
    cfg_adapt = SimConfig(duration_ms=500.0, onset_ms=0.0, adapt_inc=12.0, tau_adapt_ms=100.0, noise_std=0.0, bg_rate_hz=0.0)
    r_no = simulate(conn, drive_fn=lambda t, c: np.array([18.0]), cfg=cfg_no_adapt, seed=0)
    r_ad = simulate(conn, drive_fn=lambda t, c: np.array([18.0]), cfg=cfg_adapt, seed=0)
    assert r_ad.rates_hz[0] < r_no.rates_hz[0]


def test_counts_window_alignment_and_dtypes() -> None:
    conn = _make_sim_connectome(5, seed=3)
    cfg = SimConfig(dt_ms=0.5, bin_ms=50.0, duration_ms=1000.0, onset_ms=250.0)
    res = simulate(conn, cfg=cfg, seed=5)

    assert res.counts.shape == (20, len(conn.neuron_ids))
    assert res.counts.dtype == np.int32
    assert res.rates_hz.dtype == np.float32
    stim_from_counts = np.asarray(res.counts[5:, :].sum(axis=0)).ravel() / 0.75
    assert np.allclose(res.rates_hz, stim_from_counts, atol=1e-5)
    assert res.meta["stim_spikes"] == int(res.counts[5:, :].sum())
    assert res.meta["total_spikes"] == int(res.counts.sum())
    assert res.meta["config"]["dt_ms"] == cfg.dt_ms


def test_empty_connectome_and_validation_errors() -> None:
    empty_conn = Connectome(
        W=scipy.sparse.csr_matrix((0, 0), dtype=np.float32),
        neuron_ids=np.zeros(0, dtype=np.int64),
        signs=np.zeros(0, dtype=np.int8),
        regions=np.zeros(0, dtype=str),
        cell_types=np.zeros(0, dtype=str),
    )
    res = simulate(empty_conn, cfg=SimConfig(duration_ms=100.0, onset_ms=0.0, bin_ms=25.0))
    assert res.counts.shape == (4, 0)
    assert res.counts.dtype == np.int32
    assert res.rates_hz.shape == (0,)
    assert res.rates_hz.dtype == np.float32

    for bad_kwargs in (
        {"dt_ms": 0.0},
        {"bin_ms": -1.0},
        {"duration_ms": 0.0},
        {"tau_mem_ms": 0.0},
        {"tau_syn_ms": -5.0},
        {"tau_adapt_ms": 0.0},
        {"t_ref_ms": -0.5},
        {"onset_ms": -1.0},
        {"onset_ms": 1000.0, "duration_ms": 1000.0},
        {"v_rest": -45.0, "v_thresh": -45.0},
        {"noise_std": float("nan")},
    ):
        with pytest.raises(ValueError):
            SimConfig(**bad_kwargs)

    conn = _make_sim_connectome(3, seed=0)
    cfg = SimConfig(duration_ms=20.0, onset_ms=0.0, bin_ms=10.0)
    with pytest.raises(ValueError, match="drive_fn"):
        simulate(conn, drive_fn=lambda t, c: np.zeros(2), cfg=cfg)
    with pytest.raises(ValueError, match="rhythm_drive"):
        simulate(conn, rhythm_drive=lambda t, c: np.full(len(c.neuron_ids), np.nan), cfg=cfg)


def test_time_grid_onset_step_validation() -> None:
    with pytest.raises(ValueError, match="no sampled stimulus step"):
        SimConfig(dt_ms=5.0, duration_ms=10.0, onset_ms=9.0)

    conn = Connectome(
        W=scipy.sparse.csr_matrix((1, 1), dtype=np.float32),
        neuron_ids=np.array([1], dtype=np.int64),
        signs=np.array([1], dtype=np.int8),
        regions=np.array(["AL"], dtype=str),
        cell_types=np.array(["PN"], dtype=str),
    )
    cfg = SimConfig(dt_ms=5.0, duration_ms=15.0, onset_ms=9.0, bin_ms=5.0, noise_std=0.0, bg_rate_hz=0.0)
    pre_only_drive = lambda t_ms, _c: np.array([100.0 if t_ms < 9.0 else 0.0], dtype=np.float64)
    res = simulate(conn, drive_fn=pre_only_drive, cfg=cfg, seed=0)
    assert res.meta["total_spikes"] > 0
    assert res.meta["stim_spikes"] == 0
    assert np.array_equal(res.rates_hz, np.array([0.0], dtype=np.float32))


def test_onset_boundary_consistency_with_float_dt() -> None:
    with pytest.raises(ValueError, match="no sampled stimulus step"):
        SimConfig(dt_ms=0.3, duration_ms=1.0, onset_ms=0.9)

    conn = Connectome(
        W=scipy.sparse.csr_matrix((1, 1), dtype=np.float32),
        neuron_ids=np.array([1], dtype=np.int64),
        signs=np.array([1], dtype=np.int8),
        regions=np.array(["AL"], dtype=str),
        cell_types=np.array(["PN"], dtype=str),
    )
    cfg = SimConfig(dt_ms=0.3, duration_ms=1.3, onset_ms=0.9, bin_ms=0.3, noise_std=0.0, bg_rate_hz=0.0)

    # k=3 has t_ms=0.8999999999999999 < 0.9: pre-onset drive must not count into stim_spikes
    pre_drive = lambda t_ms, _c: np.array([600.0 if t_ms < cfg.onset_ms else 0.0], dtype=np.float64)
    res_pre = simulate(conn, drive_fn=pre_drive, cfg=cfg, seed=0)
    assert res_pre.meta["n_steps"] == 5
    assert res_pre.meta["total_spikes"] > 0
    assert res_pre.meta["stim_spikes"] == 0
    assert np.array_equal(res_pre.rates_hz, np.array([0.0], dtype=np.float32))

    # Only k=4 (t_ms=1.2 >= 0.9) activates under t_ms >= onset_ms, with stim_dur_s = 1 * dt_ms / 1000
    seen_t: list[float] = []

    def post_drive(t_ms: float, _c: Connectome) -> np.ndarray:
        seen_t.append(t_ms)
        return np.array([0.0 if t_ms < cfg.onset_ms else 600.0], dtype=np.float64)

    res_post = simulate(conn, drive_fn=post_drive, cfg=cfg, seed=0)
    post_times = [t for t in seen_t if t >= cfg.onset_ms]
    assert len(post_times) == 1
    assert post_times[0] == pytest.approx(1.2)
    assert res_post.meta["total_spikes"] == 1
    assert res_post.meta["stim_spikes"] == 1
    assert res_post.rates_hz[0] == pytest.approx(1000.0 / cfg.dt_ms)


def test_event_driven_input_matches_csr_matvec_exactly() -> None:
    import scipy.sparse
    from connectome.sim import _EventInput

    rng = np.random.default_rng(7)
    W = scipy.sparse.random(300, 300, density=0.05, format="csr", random_state=8, dtype=np.float32)
    W.data -= 0.5
    gain = np.where(rng.random(300) < 0.3, 1.1, 1.0)
    for g in (None, gain):
        event = _EventInput(W, g)
        for p in (0.0, 0.01, 0.2, 1.0):
            fired = rng.random(300) < p
            x = fired.astype(np.float64) if g is None else fired * g
            got, want = event(np.flatnonzero(fired)), W @ x
            if g is None:
                assert np.array_equal(got, want)
            else:
                assert np.allclose(got, want, rtol=0, atol=1e-12)


def test_rush_hour_check_global_and_per_region() -> None:
    conn = _make_sim_connectome(6, seed=4)
    n = len(conn.neuron_ids)
    empty_counts = scipy.sparse.csr_matrix((4, n), dtype=np.int32)
    make_res = lambda r: SimResult(counts=empty_counts, rates_hz=np.asarray(r, dtype=np.float32), dt_ms=0.5, bin_ms=50.0, duration_ms=200.0, onset_ms=0.0)

    base = make_res(np.full(n, 10.0))
    normal = make_res(np.full(n, 12.0))
    silent = make_res(np.zeros(n))
    blowup = make_res(np.full(n, 250.0))
    nonfinite = make_res(np.array([np.nan] + [10.0] * (n - 1)))

    ok = rush_hour_check(normal, base, conn=conn)
    assert ok["passed"] is True
    assert ok["reason"] == "ok"
    assert pytest.approx(ok["rate_ratio"], rel=1e-5) == 1.2
    assert ok["region_ratios"] == {"AL": pytest.approx(1.2), "LH": pytest.approx(1.2), "MB": pytest.approx(1.2)}

    assert rush_hour_check(silent, base)["passed"] is False
    assert "silent" in rush_hour_check(silent, base)["reason"]
    assert rush_hour_check(blowup, base)["passed"] is False
    assert "seizure" in rush_hour_check(blowup, base)["reason"]
    assert rush_hour_check(nonfinite, base)["passed"] is False
    assert rush_hour_check(nonfinite, base)["reason"] == "non_finite_rates"

    # Single-region collapse while global mean remains within [0.25, 2.5]
    reg_collapse = np.full(n, 10.0)
    reg_collapse[conn.regions == "AL"] = 0.5
    chk_collapse = rush_hour_check(make_res(reg_collapse), base, conn=conn)
    assert chk_collapse["passed"] is False
    assert "region_collapse:AL" in chk_collapse["reason"]

    # Single-region blowup while global mean remains within [0.25, 2.5]
    reg_blowup = np.full(n, 10.0)
    reg_blowup[conn.regions == "MB"] = 40.0
    chk_blowup = rush_hour_check(make_res(reg_blowup), base, conn=conn)
    assert chk_blowup["passed"] is False
    assert "region_blowup:MB" in chk_blowup["reason"]


def test_logging_outputs(caplog: pytest.LogCaptureFixture) -> None:
    conn = _make_sim_connectome(5, seed=6)
    cfg = SimConfig(duration_ms=150.0, onset_ms=50.0, bin_ms=50.0)
    with caplog.at_level(logging.DEBUG, logger="connectome.sim"):
        base = simulate(conn, cfg=cfg, seed=0)
        sim_r = simulate(conn, cfg=cfg, seed=1)
        rush_hour_check(sim_r, base, conn=conn)
    msgs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "simulate: N=" in msgs
    assert "sim bin=0" in msgs
    assert "rush_hour_check: passed=" in msgs
    assert "rush_hour_check regions:" in msgs


def test_rhythm_drive_is_picklable_region_restricted_and_neutral_at_zero_amp() -> None:
    import pickle
    from connectome.data import make_synthetic_connectome
    from connectome.sim import RhythmDrive
    conn = make_synthetic_connectome(60, seed=1)
    rhythm = RhythmDrive(freq_hz=10.0, amp=2.0, regions=("MB",))
    clone = pickle.loads(pickle.dumps(rhythm))
    assert clone == rhythm
    value = clone(25.0, conn)  # quarter period at 10 Hz -> sin = 1
    mb = conn.regions == "MB"
    np.testing.assert_allclose(value[mb], 2.0)
    assert np.all(value[~mb] == 0.0)
    cfg = SimConfig(duration_ms=200.0, onset_ms=50.0)
    plain = simulate(conn, cfg=cfg, seed=3)
    silent = simulate(conn, cfg=cfg, seed=3, rhythm_drive=RhythmDrive(amp=0.0))
    np.testing.assert_array_equal(plain.rates_hz, silent.rates_hz)
    strong = simulate(conn, cfg=cfg, seed=3, rhythm_drive=RhythmDrive(freq_hz=8.0, amp=6.0))
    assert not np.array_equal(plain.rates_hz, strong.rates_hz)
    with pytest.raises(ValueError):
        RhythmDrive(freq_hz=0.0)


def test_region_floor_skips_only_small_regions() -> None:
    """A tiny region past the ratio bound fails by default and is skipped below the floor."""
    from connectome.sim import region_index, rush_hour_check_rates

    labels = np.array(["big"] * 300 + ["tiny"] * 4)
    base = np.ones(labels.size)
    rates = base.copy()
    rates[300:] = 3.0  # 3x in a 4-cell region; whole brain stays near 1x
    default = rush_hour_check_rates(rates, base, labels)
    assert not default["passed"] and "region_blowup:tiny" in default["reason"]
    floored = rush_hour_check_rates(rates, base, labels, min_region_cells=200)
    assert floored["passed"] and set(floored["region_ratios"]) == {"big"}
    assert rush_hour_check_rates(rates, base, region_index(labels)) == default
    rates[:300] = 3.0  # A large region past the bound still fails under the floor.
    assert not rush_hour_check_rates(rates, base, labels, min_region_cells=200)["passed"]
    with pytest.raises(ValueError):
        rush_hour_check_rates(rates, base, labels, min_region_cells=-1)
