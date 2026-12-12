# Does wiring matter, and does the model reproduce a recorded odor response?

Two questions require different sampling units. The wiring test ranks one intact network among constrained rewires. The recording test compares one odor-response score per fly with one score per independent batch of simulations on a fixed graph.

**The strongest conclusion concerns the synthetic network.** Its downstream response exceeded both broad shuffles. Once each neuron's connection counts and strengths were fixed, the data gave little evidence for an additional advantage of the original partner choices. The three recorded flies were more variable than the simulated batches. That comparison is sensitive to one animal.

![Draw-level synthetic scores and independent response scores](layer5-results.png)

The left panel uses a structured synthetic graph with 150 neurons. The right panel compares that model to published two-photon recordings. On a separate run of the actual MaleCNS graph, the measured responses fell below the project's readiness threshold. The results below therefore support a pipeline demonstration and model criticism. A biological wiring claim requires an intact model with adequate task responses.

## 1. Original versus randomized connectivity

**Null H₀ᵣ.** Conditional on the constraints of rung r, the original weighted graph is exchangeable with the branches sampled under that rung's null. Its task score has an ordinary rank in this ensemble.

**Directional alternative H₁ᵣ.** The original graph gives a larger downstream stimulus response than expected under that null. Each rung asks a separate question. A large response measures neural activation. Behavioral accuracy would require behavioral observations and a scoring rule.

### Measurement and sampling

The same CPU simulation parameters, signed weights convention (post × pre), neuron labels and stimulus definitions apply to the original graph and all surrogates. Each trial contains stimulus and blank runs using the same noise seed. Different jobs receive deterministic seeds. The 1,000 ms trials use a 250 ms onset and 0.5 ms integration steps. For each cell, subtract its blank rate from its stimulus rate during the 750 ms response window.

| Task | Stimulated inputs | Downstream cells scored | Original mean ΔHz |
|---|---|---|---:|
| Looming threat | LPLC2 ramp | DN_escape or DNp01 | 2.417 |
| Vinegar | ORN_vinegar, ORN_DM1 or ORN_VA2 | γ KC and MBON | 1.434 |
| Female fly | LC10a with pC1 arousal | DN_approach, DNa02 or pIP10 | 2.833 |

For a graph G, first average the signed rate differences over the registered readout cells for each task and seed. Then average over seeds and give each task weight 1/3. All cells in the readout contribute, including silent and suppressed cells. The resulting statistic T(G) is in Hz. A graph contributes exactly one score, even when many trials or cells are available. The separate γ KC and whole-brain summaries for intact vinegar were 1.493 and 2.040 Hz.

**Activity and response checks.** Require all three native task readouts to average at least 1 Hz and all native guards to pass. The native check uses the paired blank. Every shuffled trial compares stimulus and blank separately to the corresponding intact condition. The guard checks the whole-network rate ratio (0.25–2.5), active fraction (at least 1%), a 200 Hz mean ceiling, and regional rates and ratios. A draw fails if any of its trials fails. Failed draws stay in the audit table. Their scores are excluded from descriptive summaries and counted conservatively as exceedances in the rank test. This upper-bounds the p-value on the full planned sample and avoids rewarding activity collapse.

### Conditional randomization

Self-loops stay fixed. Every rung preserves the signed weight multiset and uses distinct eligible off-diagonal positions.

| Rung | Additional structure retained | Scientific question |
|---|---|---|
| 1. Full | Global edge count and weights | Is there an advantage over unrestricted relocation? |
| 2. Source sign | Each presynaptic sign class keeps its weights | Does the advantage survive excitatory/inhibitory organization? |
| 3. Degree and strength | Equal signed-weight swaps preserve every in/out degree and strength | Do partner choices add information beyond per-cell totals? |
| 4. Region | Swaps stay inside one ordered source–destination region pair | Is there an advantage within the regional map? |
| 5. Proximity | All rung 4 constraints plus a prespecified distance cutoff | Does partner selection matter beyond local feasibility? |

Rung 5 fixes edges with missing coordinates or distances beyond the cutoff. The synthetic cutoff is 80 coordinate units. Soma distance approximates proximity. It does not establish physical contact between neuronal processes. The radius must be specified independently of observed edge lengths for inference.

The runner takes one walk from the observation to a common hub and independently walks out from the hub for every draw. For swap kernels the fixed proposal budget includes rejections. Reversible transitions and stationarity under the conditional null give exchangeable ranks even when branches are correlated. Equal-weight and spatial restrictions can confine the walk to a small component, limiting power. The report gives the number of distinct wiring fingerprints per rung. See [Besag and Clifford, 1989](https://doi.org/10.1093/biomet/76.4.633).

### Decision rule and observed results

For B planned draws, E passing draws scoring at least T(original), and F failed draws, use **p = (1 + E + F) / (B + 1)**. Ties favor the null. The empirical percentile is the fraction of passing draws strictly below the original, expressed as a percentage. The z-score uses the sample SD among passing draws and is descriptive. The test makes no Gaussian tail assumption.

Order the five p-values from smallest to largest, multiply them by 5, 4, 3, 2, 1 respectively, take the running maximum and clip to 1. Reject for Holm-adjusted p ≤ 0.05. With 100 draws the minimum raw p is 1/101. Even one exceedance makes the first Holm cutoff unreachable for that comparison if it is ranked first. The CLI withholds wiring decisions in smoke runs, below 99 passing draws, after failed calibration or with fewer than two distinct branch graphs.

**Observed T = 2.228 Hz.** Each rung had 100 distinct draws and zero failed jobs. Two seeds × three tasks × 501 graphs produced 3,006 paired results.

| Rung | Shuffle mean Hz | Original − mean Hz | E / 100 | Raw p | Holm p | Five-rung decision |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.406 | +1.822 | 0 | .00990 | .04950 | Reject |
| 2 | 0.994 | +1.234 | 0 | .00990 | .04950 | Reject |
| 3 | 2.073 | +0.155 | 23 | .23762 | .71287 | Retain |
| 4 | 2.516 | −0.288 | 83 | .83168 | 1 | Retain |
| 5 | 2.594 | −0.366 | 91 | .91089 | 1 | Retain |

“Retain” means insufficient evidence to reject. It cannot establish equivalence. The negative effects in rungs 4–5 go in the opposite direction from the specified alternative. Comparing adjacent p-values alone cannot identify a causal mechanism.

### Known-null controls

Each rung was checked on 100 independently generated 20-node networks. Off-diagonal edges occur independently with probability 0.2. Rung 1 uses random signs on edges. Higher rungs use the sign of the source neuron. Region labels and coordinates are independent of edge placement. A fixed continuous random projection of the adjacency tests movement and rank fairness. The calibration uses 19 branches per graph, a 100-proposal swap budget and a fixed radius of 0.8 in the unit cube. This calibration probes the samplers. A separate simulation-level check handles abnormal activity.

| Rung | Counts in five rank bins, highest first | χ² uniformity p | Raw rejection frequency at .05 |
|---|---|---:|---:|
| 1 | 24, 18, 18, 18, 22 | .809 | 5% |
| 2 | 22, 16, 24, 17, 21 | .681 | 4% |
| 3 | 19, 18, 20, 17, 26 | .645 | 3% |
| 4 | 23, 23, 15, 20, 19 | .699 | 4% |
| 5 | 24, 26, 21, 18, 11 | .141 | 8% |

Random tie-breaking is used only in the rank histogram. The rejection frequency uses conservative inclusive ranks. A no-op kernel fails the movement check. An upper-tail binomial test for excessive rejections or a rank uniformity test below .01 flags calibration. All 500 graphs had varying scores. A single graph with p > .05 is only a smoke check.

## 2. Simulated versus recorded γ KC vinegar responses

**Null H₀.** The dimensionless onset-response scores of flies and of independently simulated batches on this fixed model have the same distribution. Under this null, the group labels are exchangeable.

**Two-sided alternative H₁.** The score distributions differ in location, spread or shape. This is a model check of the first second of the odor response. Fluorescence is an indirect proxy for neural activity. The recordings provide no direct spike timing or action-potential amplitudes.

### Units, alignment and statistic

1. Use the published two-photon γ2–γ5 compartment traces for three flies. Average compartments within each fly at each timestamp. Each published fly trace averages 4–5 trials. Keep the six prestimulus and seven stimulus samples in [−1, 1) seconds. The simultaneously acquired three-photon traces would reuse the same animals. [Study and source data](https://elifesciences.org/articles/69094#fig5) · [Extraction and license](../data/README.md)
2. Run 60 new paired vinegar experiments, using 1 s of spontaneous baseline and 1 s after onset. Compute the γ KC population stimulus trace from 50 ms spike-count bins, converting counts to Hz. Average five trials per batch to approximate the recording protocol. Each of 12 batches has distinct simulation noise on the same graph. These units quantify model variability conditional on that graph. They supply no additional biological replicates.
3. For fluorescence comparisons, convolve simulated rates with a causal, unit-sum difference of exponentials (0.15 s rise and 1 s decay). Subtract each baseline mean before filtering, restore it afterwards and interpolate onto the recorded timestamps. This keeps constant spontaneous firing flat. Rate recordings skip the filter.
4. For each fly or model batch compute **S = corr(trace, 1[t ≥ 0])** on the common grid. An exactly flat trace gets S = 0. A positive value indicates a sustained increase relative to the preceding baseline. The score is invariant to positive gain and additive offset. It discards absolute amplitude and may miss a delayed peak. The full published odor pulse lasted three seconds.
5. Use **W₁**, the integral of the absolute difference between empirical cumulative distribution functions of S. Larger distances indicate disagreement in either direction. Shuffle labels of entire units. Pooling time points, compartments or individual neurons as independent observations would exaggerate precision. For small samples enumerate all allocations. For larger samples use seeded label permutations with the plus-one correction. The primary p-value counts distances at least as large as observed.

### Results and sensitivity

The three fly scores were **0.447, −0.801 and 0.824** (mean 0.157). The 12 model batches ranged from 0.422 to 0.829 (mean 0.706). The correlation of the two mean time courses was 0.335. This last number describes alignment and uses no independent-time-bin significance test.

| Measure | Statistic | p | Interpretation |
|---|---:|---:|---|
| Primary Wasserstein distance | 0.5754 | 22/455 = .04835 | Marginal evidence for a distribution mismatch at the separate .05 threshold |
| Two-sample Kolmogorov–Smirnov | 0.5833 | .33846 | Largest gap between empirical CDFs |
| Mann–Whitney U, model first | 24 | .44835 | Relative ranking of model and fly scores |

The primary test enumerates all C(15, 3) = 455 allocations. KS and U are secondary diagnostics. Omitting flies 1, 2 and 3 in turn yields permutation p-values of .0879, .2418 and .0220. The second fly accounts for much of the observed spread. Three animals offer limited precision and the model omits between-animal anatomical variability. The discrepancy could reflect biological heterogeneity, measurement noise, a calcium-model mismatch or wiring. The test cannot distinguish these explanations.

### Multiplicity across questions

The project specifies a five-rung wiring family and a separate recording comparison. If the claim is that **any of the six comparisons** shows a difference, use the joint Holm values in the report. Rungs 1 and 2 each give .05941, rung 3 gives .71287, rungs 4 and 5 give 1, and the appendix gives .19341. **None reaches .05 across the combined family.** The numerical results are exploratory and use one synthetic graph.

## Readiness for specific lesion experiments

With the supplied MaleCNS binary graph and minimum of five synapses, 165,122 neurons and 6,206,071 stored edges entered the intact check. One seed yielded 0 Hz for looming, 0.106 Hz for vinegar and 0 Hz for female fly. Activity guards passed, while every task fell below the 1 Hz readout floor. A near-zero intact response leaves little measurable response to lose. Resolve this floor effect before interpreting lesion deficits on MaleCNS.

On the synthetic model, descriptive spectral radius was 114.13 versus 78.24 for one matched ER baseline. The vinegar activation participation ratio was 8.74 with three modes above the estimated Marchenko–Pastur edge. The optional two-generation block-gain search retained 63.2% of edges and increased held-out reward from 2.64 at initialization to 3.87, versus 2.09 for the original. The optimized vinegar response fell from 2.10 Hz on the held-out original to approximately zero. The aggregate reward can conceal task loss. These are exploratory diagnostics outside the two primary tests.

## Reproduce the analysis

From the repository root, install the dependencies in a Python 3.10+ environment. The included fly excerpt allows offline analysis. Use a fresh output directory when changing the sweep design.

```bash
python3 -m pip install -e .
python3 -m pytest -v
python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2
python3 scripts/run_pipeline.py --synthetic --n-draws 100 --n-seeds 2 --n-jobs 3 --out-dir outputs/layer5/sweep --optimize
python3 scripts/run_pipeline.py --data-dir reference/connectome-exploration/site/public/data --native-only --n-seeds 1 --out-dir outputs/layer5/native-check
```

The seed defaults to 0. The first synthetic command checks the workflow on four draws per rung. Its appendix uses the full independent 60-trial protocol. The 100-draw command reproduces the reported wiring analysis. Omit the optional optimization flag for the primary tests alone. A binary full sweep needs an explicit spatial radius in the source coordinate system. For parallel shards pass distinct zero-based `--shard-id` values and a common `--num-shards`, configuration and output directory. After all shards finish, rerun without sharding to verify the archives, fill missing jobs and reduce once.

- `report.json` contains native checks, inference, calibration, the actual unit scores, aligned mean trajectories, variance components, spectral diagnostics and optional search results. A failed native gate or native-only request returns just the readiness report.
- `trials.csv` includes failed guards for audit. `activations.csv` summarizes valid trials for readouts, γ KC and the entire brain. The bootstrap intervals describe observed seed or draw variation. Conditional hub draws share a common hub.
- `scores.csv` contains one row per entire graph, the joint activity flag and wiring fingerprint. Nonfinite descriptive outputs serialize as null in JSON. A null decision indicates withheld inference.
- For another recording use `--recordings path.csv`. Use the supplied onset-relative time grid or a comparable grid with at least two shared samples on each side of onset, one independent subject per cell_id and either dff or rate_hz. If a file has many cells from one animal, first average those cells within the animal. Use at least two independent animals. Confirm compatible odor, timing and trial averaging before interpreting any new comparison.

Implementation links — [wiring tests and calibration](../src/connectome/hypothesis.py), [response preprocessing](../src/connectome/appendix.py), [draw reduction](../src/connectome/results.py), [runner](../src/connectome/runner.py), [CLI](../scripts/run_pipeline.py), [optimization](../src/connectome/rl.py).
