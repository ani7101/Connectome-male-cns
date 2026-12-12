"""Unit tests for src/connectome/spectral.py (Layer 3B)."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

import connectome.spectral as spectral_mod
from connectome.data import make_synthetic_connectome
from connectome.experiments import run_experiment
from connectome.sim import SimConfig, simulate
from connectome.spectral import activation_spectrum, erdos_renyi_baseline, graph_spectrum
from connectome.types import Connectome


def test_layer3b_boundary_and_no_reference_imports() -> None:
    spectral_path = Path(__file__).resolve().parents[1] / "src" / "connectome" / "spectral.py"
    tree = ast.parse(spectral_path.read_text())
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    connectome_imports = sorted(m for m in imported_modules if m.startswith("connectome"))
    allowed = {"connectome.types", "connectome.data", "connectome.sim", "connectome.experiments"}
    assert set(connectome_imports).issubset(allowed)
    assert "connectome.runner" not in connectome_imports
    assert not any("reference" in m for m in imported_modules)


def test_erdos_renyi_baseline_determinism_density_and_immutability() -> None:
    conn = make_synthetic_connectome(80, seed=0)
    # Add a self-loop to verify ER baseline removes diagonal and keeps diagonal 0
    w_with_diag = conn.W.copy()
    w_with_diag[0, 0] = 5.0
    conn_diag = Connectome(
        W=w_with_diag, neuron_ids=conn.neuron_ids, signs=conn.signs,
        regions=conn.regions, cell_types=conn.cell_types, sides=conn.sides,
        coords=conn.coords, meta=dict(conn.meta),
    )

    er1 = erdos_renyi_baseline(conn_diag, seed=42)
    er2 = erdos_renyi_baseline(conn_diag, seed=42)
    er3 = erdos_renyi_baseline(conn_diag, seed=43)

    assert isinstance(er1, Connectome)
    assert er1.W.shape == conn_diag.W.shape
    assert np.array_equal(er1.W.toarray(), er2.W.toarray())
    assert not np.array_equal(er1.W.toarray(), er3.W.toarray())
    assert np.all(er1.W.diagonal() == 0)
    assert er1.meta["mode"] == "erdos_renyi"
    assert er1.meta["seed"] == 42

    n = conn_diag.W.shape[0]
    w_off = conn_diag.W.copy()
    w_off.setdiag(0)
    w_off.eliminate_zeros()
    expected_p = w_off.nnz / (n * (n - 1))
    assert er1.meta["p"] == pytest.approx(expected_p)
    actual_p = er1.W.nnz / (n * (n - 1))
    assert actual_p == pytest.approx(expected_p, abs=0.03)

    with pytest.raises(TypeError):
        er1.W[0, 1] = 1.0
    with pytest.raises(TypeError):
        er1.meta["mode"] = "mutated"

    # Edge cases: N=1 and empty edges
    tiny = Connectome(
        W=scipy.sparse.csr_matrix([[3.0]]),
        neuron_ids=np.array([1], dtype=np.int64),
        signs=np.array([1], dtype=np.int8),
        regions=np.array(["R"]),
        cell_types=np.array(["T"]),
    )
    er_tiny = erdos_renyi_baseline(tiny, seed=0)
    assert er_tiny.W.nnz == 0
    assert er_tiny.meta["p"] == 0.0


def test_graph_spectrum_edge_cases_disconnected_and_large_sparse() -> None:
    # N=0 and N=1
    s0 = graph_spectrum(np.zeros((0, 0)))
    assert s0["top_eigenvalues"].size == 0
    assert s0["spectral_radius"] == 0.0
    assert s0["algebraic_connectivity"] == 0.0

    s1 = graph_spectrum(np.array([[-3.5]]))
    assert s1["spectral_radius"] == pytest.approx(3.5)
    assert s1["spectral_norm"] == pytest.approx(3.5)
    assert s1["algebraic_connectivity"] == 0.0

    # Disconnected two-component graph -> algebraic_connectivity == 0
    block = np.ones((4, 4)) - np.eye(4)
    disc = np.block([[block, np.zeros((4, 4))], [np.zeros((4, 4)), block]])
    s_disc = graph_spectrum(disc, k=4)
    assert s_disc["algebraic_connectivity"] == pytest.approx(0.0, abs=1e-10)

    # Connected graph -> algebraic_connectivity > 0
    conn_mat = disc.copy()
    conn_mat[0, 4] = conn_mat[4, 0] = 1.0
    s_conn = graph_spectrum(conn_mat, k=4)
    assert s_conn["algebraic_connectivity"] > 0.1

    # Connectome input includes er_spectral_radius
    conn = make_synthetic_connectome(60, seed=0)
    s_c = graph_spectrum(conn, k=10, seed=5)
    assert "er_spectral_radius" in s_c
    assert s_c["er_spectral_radius"] >= 0.0
    assert s_c["top_eigenvalues"].shape == (10,)
    assert s_c["top_singular_values"].shape == (10,)

    # Large sparse matrix (N=120, k=10) exercising ARPACK path
    rng = np.random.default_rng(7)
    sp = scipy.sparse.random(120, 120, density=0.08, random_state=rng, format="csr")
    sp.data = rng.normal(0.0, 1.0, size=sp.nnz)
    s_sp = graph_spectrum(sp, k=10, seed=0)
    dense_eigs = np.linalg.eigvals(sp.toarray())
    dense_top_rho = float(np.max(np.abs(dense_eigs)))
    assert s_sp["spectral_radius"] == pytest.approx(dense_top_rho, rel=1e-5)
    assert s_sp["spectral_norm"] == pytest.approx(float(np.linalg.svd(sp.toarray(), compute_uv=False)[0]), rel=1e-5)

    # Validation errors
    with pytest.raises(ValueError):
        graph_spectrum(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        graph_spectrum(np.eye(3), k=0)
    with pytest.raises(ValueError):
        graph_spectrum(np.array([[np.nan, 0.0], [0.0, 1.0]]))


def test_graph_spectrum_arpack_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(11)
    sp = scipy.sparse.random(80, 80, density=0.1, random_state=rng, format="csr")
    sp.data = rng.normal(size=sp.nnz)

    def _boom(*args, **kwargs):
        raise scipy.sparse.linalg.ArpackNoConvergence("forced", np.array([]), np.array([[]]))

    monkeypatch.setattr(scipy.sparse.linalg, "eigs", _boom)
    monkeypatch.setattr(scipy.sparse.linalg, "svds", _boom)
    res = graph_spectrum(sp, k=5, seed=0)
    assert res["converged"] is True
    assert res["spectral_radius"] == pytest.approx(float(np.max(np.abs(np.linalg.eigvals(sp.toarray())))), rel=1e-6)
    assert res["spectral_norm"] == pytest.approx(float(np.linalg.svd(sp.toarray(), compute_uv=False)[0]), rel=1e-6)


def test_graph_spectrum_no_dense_fallback_above_max_dense_n(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rng = np.random.default_rng(17)
    sp = scipy.sparse.random(80, 80, density=0.1, random_state=rng, format="csr")
    sp.data = rng.normal(size=sp.nnz)

    def _forbid_dense(*args, **kwargs):
        raise AssertionError("toarray()/todense() must not be called when n > MAX_DENSE_N")

    def _boom(*args, **kwargs):
        raise scipy.sparse.linalg.ArpackNoConvergence("forced", np.array([]), np.array([[]]))

    monkeypatch.setattr(spectral_mod, "MAX_DENSE_N", 32)
    monkeypatch.setattr(scipy.sparse._compressed._cs_matrix, "toarray", _forbid_dense)
    monkeypatch.setattr(scipy.sparse._base._spbase, "toarray", _forbid_dense)
    monkeypatch.setattr(scipy.sparse._base._spbase, "todense", _forbid_dense)
    monkeypatch.setattr(scipy.sparse.linalg, "eigs", _boom)
    monkeypatch.setattr(scipy.sparse.linalg, "svds", _boom)
    monkeypatch.setattr(scipy.sparse.linalg, "eigsh", _boom)

    with caplog.at_level(logging.WARNING, logger="connectome.spectral"):
        res = graph_spectrum(sp, k=5, seed=0)

    assert res["converged"] is False
    assert res["top_eigenvalues"].shape == (5,)
    assert np.all(np.isnan(res["top_eigenvalues"]))
    assert res["top_singular_values"].shape == (5,)
    assert np.all(np.isnan(res["top_singular_values"]))
    assert np.isnan(res["spectral_radius"])
    assert np.isnan(res["spectral_norm"])
    assert np.isnan(res["algebraic_connectivity"])
    assert np.isnan(res["spectral_radius_vs_girko"])
    assert np.isfinite(res["girko_radius"])
    assert np.isfinite(res["wigner_edge"])
    assert "without dense fallback" in caplog.text

    # Connectome path also avoids dense fallback when n > MAX_DENSE_N
    conn = make_synthetic_connectome(80, seed=1)
    res_conn = graph_spectrum(conn, k=5, seed=0)
    assert res_conn["converged"] is False
    assert np.isnan(res_conn["er_spectral_radius"])


def test_graph_spectrum_girko_wigner_scaling() -> None:
    rng = np.random.default_rng(123)
    n = 150
    mat = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, n))
    np.fill_diagonal(mat, 0.0)
    spec = graph_spectrum(mat, k=20)
    assert spec["girko_radius"] == pytest.approx(1.0, abs=0.08)
    assert spec["spectral_radius_vs_girko"] == pytest.approx(1.0, abs=0.25)
    assert spec["er_mean_outlier"] == pytest.approx(0.0, abs=0.2)

    sym = 0.5 * (mat + mat.T)
    sym_spec = graph_spectrum(sym, k=20)
    # Symmetric Wigner semicircle edge 2 * sqrt(N * var_sym) matches spectral_radius
    assert sym_spec["spectral_radius"] == pytest.approx(sym_spec["wigner_edge"], rel=0.15)


def test_activation_spectrum_pr_mp_edge_sim_types_and_held_out() -> None:
    rng = np.random.default_rng(9)
    t_len, n_feat = 300, 40

    # Rank-1 vs isotropic activity
    z = rng.normal(0.0, 1.0, size=(t_len, 1))
    u = rng.normal(0.0, 1.0, size=(1, n_feat))
    u /= np.linalg.norm(u)
    rank1 = z @ u
    res_r1 = activation_spectrum(rank1)
    assert res_r1["participation_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert res_r1["explained_variance_ratio"][0] == pytest.approx(1.0, abs=1e-6)

    iso = rng.normal(0.0, 1.0, size=(t_len, n_feat))
    res_iso = activation_spectrum(iso)
    assert res_iso["participation_ratio"] > 25.0

    # Plant strong signal mode above Marchenko-Pastur bulk noise
    noise = rng.normal(0.0, 1.0, size=(t_len, n_feat))
    signal = 8.0 * z @ u
    res_planted = activation_spectrum(noise + signal)
    assert res_planted["mp_bulk_edge"] > 1.0
    assert res_planted["n_above_mp"] >= 1
    assert res_planted["eigenvalues"][0] > res_planted["mp_bulk_edge"]

    # Held-out projection: matched subspace vs orthogonal subspace
    ho_matched = rng.normal(0.0, 1.0, size=(80, 1)) @ u
    res_match = activation_spectrum(rank1, held_out_X=ho_matched)
    assert res_match["held_out_reconstruction_r2"] > 0.8
    assert res_match["held_out_spectrum_corr"] > 0.8

    v_orth = rng.normal(0.0, 1.0, size=(1, n_feat))
    v_orth -= (v_orth @ u.T) * u
    v_orth /= np.linalg.norm(v_orth)
    ho_orth = rng.normal(0.0, 1.0, size=(80, 1)) @ v_orth
    res_orth = activation_spectrum(rank1, held_out_X=ho_orth)
    assert res_orth["held_out_reconstruction_r2"] < 0.05
    assert res_orth["held_out_spectrum_corr"] < 0.2

    # Edge cases: zero variance and T < 2
    res_zero = activation_spectrum(np.ones((10, 5)), held_out_X=np.ones((4, 5)))
    assert res_zero["participation_ratio"] == 0.0
    assert res_zero["n_above_mp"] == 0
    assert res_zero["held_out_reconstruction_r2"] == 0.0
    assert np.all(np.isfinite(res_zero["eigenvalues"]))

    res_t1 = activation_spectrum(np.ones((1, 5)))
    assert res_t1["participation_ratio"] == 0.0
    assert res_t1["eigenvalues"].size == 0

    # SimResult and PairedSimResult support
    conn = make_synthetic_connectome(60, seed=0)
    sim_res = simulate(conn, drive_fn=None, cfg=SimConfig(duration_ms=500.0, onset_ms=100.0), seed=0)
    paired_res = run_experiment(conn, "vinegar", seed=0)
    s_sim = activation_spectrum(sim_res)
    s_paired = activation_spectrum(paired_res)
    assert s_sim["eigenvalues"].ndim == 1
    assert s_paired["participation_ratio"] >= 0.0

    with pytest.raises(ValueError):
        activation_spectrum(np.zeros((2, 3, 4)))
    with pytest.raises(ValueError):
        activation_spectrum(iso, held_out_X=np.zeros((10, n_feat + 1)))
    with pytest.raises(ValueError):
        activation_spectrum(iso, held_out_X=np.zeros((1, n_feat)))


def test_activation_spectrum_wide_matrix_mp_normalization() -> None:
    rng = np.random.default_rng(42)
    t_len, n_feat = 30, 200
    noise_var = 1.5
    pure_noise = rng.normal(0.0, np.sqrt(noise_var), size=(t_len, n_feat))
    res_noise = activation_spectrum(pure_noise)
    assert res_noise["mp_sigma2"] == pytest.approx(noise_var, rel=0.15)

    unit_noise = rng.normal(0.0, 1.0, size=(t_len, n_feat))
    z = rng.normal(0.0, 1.0, size=(t_len, 1))
    u = rng.normal(0.0, 1.0, size=(1, n_feat))
    u /= np.linalg.norm(u)
    res_planted = activation_spectrum(unit_noise + 8.0 * (z @ u))
    assert res_planted["mp_sigma2"] == pytest.approx(1.0, abs=0.6)
    assert res_planted["mp_sigma2"] < 2.0  # not inflated by N / T (~6.67)
    assert res_planted["n_above_mp"] >= 1
    assert res_planted["eigenvalues"][0] > res_planted["mp_bulk_edge"]


def test_logging_outputs(caplog: pytest.LogCaptureFixture) -> None:
    conn = make_synthetic_connectome(40, seed=0)
    with caplog.at_level(logging.INFO, logger="connectome.spectral"):
        _ = erdos_renyi_baseline(conn, seed=0)
        _ = graph_spectrum(conn, k=5, seed=0)
        _ = activation_spectrum(np.random.default_rng(0).normal(size=(30, 10)))
    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "erdos_renyi_baseline" in messages
    assert "graph_spectrum" in messages
    assert "activation_spectrum" in messages


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_large_sparse_spectrum_rejects_unsupported_k(offset):
    n = spectral_mod.MAX_DENSE_N + 1
    with pytest.raises(ValueError, match="Sparse eigensolver requires"):
        graph_spectrum(scipy.sparse.eye(n), k=n + offset)


def test_report_radii_match_full_spectrum_without_laplacian(monkeypatch):
    conn = make_synthetic_connectome(100, seed=3)
    expected = graph_spectrum(conn, k=5, seed=3)
    monkeypatch.setattr(spectral_mod, "_algebraic_connectivity", lambda *_: pytest.fail("unneeded solve"))
    got = spectral_mod.spectral_radii(conn, seed=3)
    assert got["converged"]
    for name in ("spectral_radius", "er_spectral_radius"):
        assert got[name] == pytest.approx(expected[name], rel=1e-5)
