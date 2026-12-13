# Lesions, double dissociation and NMF latent tests

This page covers the proposal's lesion experiments (2×2 lesion × task), their extension to connectivity (2×2×2 wiring × lesion × task), and the NMF reduction applied before testing. Code: [dissociation.py](../src/connectome/dissociation.py), [latent.py](../src/connectome/latent.py), [run_dissociation.py](../scripts/run_dissociation.py).

## Design

| Factor | Levels | Implementation |
|---|---|---|
| Task | X reward (`vinegar`) · Y threat (`looming_threat`) | `--task-x`, `--task-y`; `--extra-tasks` adds tasks to the latent analysis |
| Lesion | A mushroom body γ Kenyon cells `^KCg(?:-\|$)` · B visual threat `^LPLC2$\|^LC4$` | `--lesion-a`, `--lesion-b`, default mode `outgoing` |
| Control lesion | `A_ctrl`, `B_ctrl`: same size, matched region and degree strata, disjoint from all lesion targets and readout cells | `make_matched_random_mask(exclude=...)` |
| Wiring | original · rungs 1–5 constrained rewires | lesions applied after rewiring (`rewire → apply_lesion → run_experiment`) |

Check `control_matching` for each target. Some small graphs have too few eligible controls in an exact stratum. A region or degree-bin mismatch makes readout and latent lesion effects descriptive. The CLI retains the deficits and crossover pattern for inspection, sets native sign-flip p to null and withholds DDI rejection decisions.

**Readouts never contain lesioned cells.** Each task is scored on its registered readout minus every lesion and control cell, and this lesion-free readout is the same in all conditions. For vinegar the readout is therefore the MBONs downstream of the lesioned γ Kenyon cells. Without this exclusion, an `incoming` or `both` lesion would silence the cells it is scored on, and an `outgoing` lesion would be diluted by lesioned cells that keep firing. The CLI refuses designs that leave a readout empty. For an MBON-only lesion, pass `--lesion-a '^MBON'` and pick a task whose readout lies downstream of the MBONs.

**Lesion B removes the stimulated looming inputs' outputs.** It is a positive control for the threat pathway, so a threat deficit is expected by construction. The informative part is the absence of a reward deficit and the comparison with shuffled wirings.

Every lesion of one (wiring, task, replicate) reuses the intact job's seed (`common_lesion_seeds`), so each deficit is a paired difference under identical noise.

## Statistics

For a graph *g*, task *T* and lesion *L*, the deficit is the intact readout response minus the lesioned response, in Hz. Subtracting the matched control gives the specific deficit d′(L, T) = d(L, T) − d(L_ctrl, T). The double dissociation index is

DDI(g) = [d′(A, X) − d′(A, Y)] + [d′(B, Y) − d′(B, X)].

The DDI also rises when a lesion *enhances* the other task, so it cannot stand alone. A **crossover** uses the classical criterion and reproduces the proposal's predicted table. It requires d′(A, X) > 0 and d′(B, Y) > 0, so that each lesion impairs its own task, and both brackets must also be positive. The per-graph CSV lists all four specific deficits.

1. **2×2 on the original graph.** Per-seed DDIs enter an exact one-sided sign-flip test. With *n* seeds the smallest attainable p is 2⁻ⁿ. Use at least 8 seeds (p ≥ 1/256) for a native claim. Seeds measure simulation noise on one graph, not animals.
2. **2×2×2 with shuffled wiring.** Each graph contributes one DDI. The original DDI is ranked among the draws of each rung with the same Besag–Clifford test and five-rung Holm correction as the wiring null ([hypotheses](hypotheses.md)). Failed guards count as exceedances. With 99 or more draws per rung the test can reject. Smaller runs report ranks only. A large original DDI relative to the shuffles supports the claim that biological wiring underlies the specialization.
3. **Factorial table.** Mean deficit and bootstrap interval for each wiring × lesion × task cell. Shuffled rungs average seeds within each draw first.

The MaleCNS re-analysis applies the activity guard with a 200-cell minimum region size and tests H1 on looming and vinegar. Those rules and the calibration and seed rules were fixed beforehand ([pre-registered rules](../IMPLEMENTATION_PLAN.md#pre-registered-analysis-rules-for-the-malecns-re-analysis-2026-12-13)). A high-power confirmatory rerun on fresh draws follows its own [pre-registration](../IMPLEMENTATION_PLAN.md#pre-registered-confirmatory-rerun-2026-12-13): 5,000 intact draws for H1, 1,000 draws × 4 seeds for the lesion test, 32 native seeds, and a relevance rule (the original beats at least 99% of shuffles).

## NMF before testing

Readout means discard most of the network. The latent step keeps whole-network structure with few variables:

1. For each job, take the stimulus-minus-blank rate of every neuron. Exclude the directly driven input and modulator populations of all tasks, because the drive sets their response on every wiring alike. Average by cell type (`--group-by regions` or `neurons` are alternatives).
2. Split signs into nonnegative halves, [max(f, 0), max(−f, 0)].
3. Fit one NMF basis on every valid job of the design. Every graph contributes the same job grid, so the basis is a symmetric function of the original graph and its surrogates, and conditional ranks remain exchangeable. Without `--nmf-components`, the smallest *k* explaining 90% of ‖X‖² is chosen (`--nmf-explained`, `--nmf-max`).
4. Two tests then run on the latent loadings:
   - **Latent DDI.** Replace the readout deficit by the latent distance ‖z_intact − z_lesion‖ and reuse steps 1–3 of the statistics.
   - **Task separability.** For each intact graph, take the mean pairwise cosine distance between task centroids. This asks whether distinct behaviours occupy distinct regions of a shared manifold (research question 1). Cosine ignores magnitude, so a graph is invalid if any task centroid falls below 10% of the median centroid norm pooled over graphs with passing intact guards. Invalid graphs count as exceedances, so an unresponsive surrogate cannot win. Its rank test uses the same rungs. The participation ratio of the latent loadings is reported as an intrinsic dimension.

`nmf_components.csv` lists the top cell types per component and `latent.csv` the loadings per job. `run_pipeline.py --nmf` adds the separability test to the intact wiring analysis.

## Running

```bash
# Synthetic 2x2 (original graph only), 8 seeds
python3 scripts/run_dissociation.py --synthetic --rungs --n-seeds 8 --out-dir outputs/diss-native
# Synthetic 2x2x2 smoke: 4 draws per rung, ranks only
python3 scripts/run_dissociation.py --synthetic --n-draws 4 --n-seeds 2 --n-jobs 8 --extra-tasks female_fly
# MaleCNS: calibrate drive once, then reuse it
python3 scripts/calibrate_drive.py --data-dir DATA --n-jobs 9 --out outputs/malecns/drive_calibration.json
python3 scripts/run_dissociation.py --data-dir DATA --rungs --n-seeds 8 --n-jobs 8 \
  --drive-calibration outputs/malecns/drive_calibration.json --out-dir outputs/malecns/diss-native
```

On NYU Torch, use `bash scripts/submit_sweep.sh ACCOUNT full --radius R` (100 draws per rung, 2 seeds, vinegar, looming and courtship, 12 shards × 32 CPUs). See [the full design on Torch](torch-pilot.md#full-design-on-torch-recommended). With all five rungs present, `report.json` also carries `intact_wiring`, the original-versus-shuffled test on the intact jobs scored on each task's registered readout, and `wiring_report`, the response-gated `run_pipeline.py` report (response gate, integration, variance, wiring test, appendix, joint Holm, spectra, `--optimize` search) built from the same jobs. No separate wiring sweep is needed.

Outputs: `report.json` (native DDI, sign-flip test, factorial table, wiring tests, NMF summary), `deficits.csv`, `ddi_readout.csv`, `ddi_latent.csv`, `latent.csv`, `nmf_components.csv`, `trials.csv`.

## First MaleCNS result (original graph, 2×2)

Calibrated drive (vinegar ×6, looming ×4), `outgoing` lesions, 8 paired seeds, 8 CPUs, 20 minutes. Lesion-free readouts: 97 MBONs (vinegar, intact 6.71 Hz) and 2 DNp01 cells (looming, intact 14.5 Hz). Lesions: A has 1,557 γ KCs and B has 311 LPLC2 + LC4 cells, each with a matched control. Three of 80 jobs failed activity guards, so this graph is flagged invalid for the crossover.

| Lesion | Vinegar deficit (Hz, 95% CI) | Looming deficit (Hz, 95% CI) |
|---|---:|---:|
| A γ KC | −3.54 (−4.28, −2.86) | −0.25 (−1.67, 0.83) |
| A control | 0.56 (0.37, 0.76) | 2.33 (0.75, 4.00) |
| B LPLC2 + LC4 | 0.10 (−0.02, 0.24) | 14.50 (13.33, 15.83) |
| B control | 0.12 (−0.17, 0.44) | −0.57 (−2.00, 1.05) |

Lesion B is a selective, complete threat deficit. Lesion A is not a reward deficit. Removing γ KC output increases MBON firing in this model. The DDI of 12.6 Hz over six valid seeds is descriptive. The updated reducer withholds the native p-value whenever any required seed fails. These incomplete data cannot establish a crossover. The result supports a single dissociation, and the proposal's predicted double dissociation is not reproduced with this lesion A and readout. Seeds measure simulation noise on one graph. The 2×2×2 comparison against shuffled wirings needs the Torch sweep.

## Limits

- Readouts are firing-rate changes, not behaviour. "Impaired" means a reduced evoked readout response.
- The rhythm option (`--rhythm-hz`) adds a sinusoidal field to stimulus and blank alike. Comparing wiring effects with and without it tests the abstract's question of whether rhythms loosen the wiring's grip. Run each condition in its own output directory.
- Embodiment in MuJoCo remains outside this repository's scope (AGENTS.md). See IMPLEMENTATION_PLAN.md for the open decision.
