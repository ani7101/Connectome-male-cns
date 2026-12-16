# Male fly connectome experiments

**Project page: [Connectome: Resilience and Reliability](https://ani7101.github.io/Connectome-male-cns/)** · [How the experiment works](https://ani7101.github.io/Connectome-male-cns/experiment/) · Interactive visualizations: [FlyScope](https://ani7101.github.io/Connectome-male-cns/presentation/)

**Does the wiring of a fly’s nervous system change how it responds to a looming object, a food odor, or a potential mate?** This project runs paired stimulus and blank trials in a spiking neural network, compares intact wiring with constrained rewires, lesions specific circuits to test for double dissociations, reduces whole-network responses with NMF before testing, and compares a simulated vinegar response with published fly recordings.

[Explore FlyScope](#explore-flyscope) · [Run the model](#run-the-model) · [Experiments and papers](#experiments-and-papers) · [Lesions and NMF](#lesions-double-dissociation-and-nmf) · [Results](#what-the-results-show) · [NYU Torch guide](docs/torch-pilot.md)

**Current evidence.** The interactive simulations use a 150-neuron synthetic network. Only the vinegar imaging view includes biological recordings. In a separate two-seed MaleCNS pilot, all three responses fell below the project’s 1 Hz readiness threshold. The cause was weak drive: the stimulated sensory cells fired too slowly (LPLC2 at 3.6 Hz) to recruit their targets. With [drive calibration](#calibrate-stimulus-intensity-on-malecns), which sets intensity from sensory firing alone, the MaleCNS looming response rose to 15.7 Hz and vinegar to 2.35 Hz (two seeds). Courtship stayed at 0.17 Hz even with LC10a firing at 60–96 Hz. Its readout (DNa02, pIP10) is not driven by this pathway in the model, so the three-task gate still fails. Interpret the current results as a test of the workflow. The pilot is insufficient to draw conclusions about biological wiring or lesion effects.

## Explore FlyScope

Open [presentation/index.html](presentation/index.html) in a browser **from your local checkout**. The bundled replays work without Python or a cluster. To serve the site locally instead, run this command from the repository root and visit [localhost:8765](http://127.0.0.1:8765/).

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory presentation
```

Choose **Courtship**, jump to onset and press play. Pause when the target is visible. Switch between **Both cues**, **Visual only**, **Arousal only** and **Blank**. The teal dashed trace shows the matched blank. The violet trace keeps the selected test condition visible while you change the scene. The readouts follow the cursor, while the mean change covers the entire post-onset period.

For a portable demo, run `python3 scripts/package_presentation.py` and copy `outputs/FlyScope.html` to the presentation computer. See the [presenter’s guide](docs/flyscope.md) for shortcuts, a walkthrough and instructions for regenerating the traces.

## Experiments and papers

Each standard trial lasts one second. At 250 ms, the simulator starts driving a selected neural population. The paired blank uses the same random seed and background activity settings with the task input turned off. For each pair, the score is the mean firing rate across the designated readout neurons during the final 750 ms, minus the corresponding blank rate.

The scenes illustrate the inputs. The [experiment definitions](src/connectome/experiments.py) drive neurons directly. The model does not process video, track an animal’s movement or score behavioral success.

### 1. Looming threat · `looming_threat`

**Does an approaching object increase activity in the escape pathway?** The display shows an expanding disk or an empty screen. The model ramps input to LPLC2 neurons from 30% toward full strength and reads out cells labeled `DN_escape` or `DNp01`.

- Klapoetke et al. (2017), [Ultra-selective looming detection from radial motion opponency](https://doi.org/10.1038/nature24626), *Nature*. The authors identified how LPLC2 neurons selectively respond to expanding visual motion. This motivates the model’s input population.
- Ache et al. (2019), [Neural basis for looming size and velocity encoding in the Drosophila giant fiber escape pathway](https://doi.org/10.1016/j.cub.2019.01.079), *Current Biology*. The study distinguishes size information from LPLC2 and velocity information from LC4. The demo simplifies this circuit to a single LPLC2 ramp and cannot predict takeoff timing.

### 2. Apple cider vinegar · `vinegar`

**Does food odor change activity in the mushroom body?** The model applies a constant input to cells labeled `ORN_vinegar`, `ORN_DM1` or `ORN_VA2`. The standard score pools γ Kenyon cells and mushroom body output neurons. The **Fly recordings** view uses a separate γ Kenyon cell comparison so that the model population more closely matches the imaging experiment.

- Semmelhack & Wang (2009), [Select Drosophila glomeruli mediate innate olfactory attraction and aversion](https://doi.org/10.1038/nature07983), *Nature*. Silencing DM1 or VA2 reduced attraction to dilute vinegar. This motivates the olfactory channels used here.
- Aragon et al. (2022), [Multiphoton imaging of neural structure and activity in Drosophila through the intact cuticle](https://elifesciences.org/articles/69094#fig5), *eLife*. **Figure 5 supplies the recorded data.** The [bundled excerpt](data/aragon_gamma_2p.csv) averages γ2–γ5 within each of three flies and retains 13 timestamps around odor onset. Figure 6 inspired the treadmill illustration. It describes a separate walking assay.

The published pulse lasted three seconds. The excerpt covers about 0.88 seconds on either side of onset. Compare response timing and direction across the measured fluorescence (ΔF/F₀) and calcium-filtered simulated firing (Hz). The two axes have different units. See [data provenance, transformations and CC BY 4.0 attribution](data/README.md).

### 3. Female visual target and courtship · `female_fly`

**How much does each input contribute to the male model’s response?** The standard stimulus combines LC10a visual input with a separate drive to cells matching `pC1_`. FlyScope also isolates each input and shows the matched blank. The readout pools available cells labeled `DN_approach`, `DNa02` or `pIP10`.

- Ribeiro et al. (2018), [Visual projection neurons mediating directed courtship in Drosophila](https://doi.org/10.1016/j.cell.2018.06.020), *Cell*. The authors linked LC10 visual projection neurons to orientation and proximity during courtship.
- Hindmarsh Sten et al. (2021), [Sexual arousal gates visual processing during Drosophila courtship](https://doi.org/10.1038/s41586-021-03714-w), *Nature*. The study links P1 activity to changes in LC10a visual gain. The simulation supplies two independent drives. Its broader pC1 selector and additive inputs do not reproduce the paper’s specific P1 gain mechanism.

### Extended task battery

Six further tasks follow input → readout paths that exist in MaleCNS. They are registered alongside the three core tasks and selected with `--experiments`. Defaults remain the three core tasks, so earlier synthetic results reproduce unchanged. The synthetic graph lacks these cell types, so run them on MaleCNS.

| Task | Category | Driven input → readout | Motivating study |
|---|---|---|---|
| `lc4_escape` | threat | LC4 → DNp01, DNp02, DNp04 | Ache et al. (2019), [Current Biology](https://doi.org/10.1016/j.cub.2019.01.079) |
| `co2_avoidance` | threat | ORN_V → V-glomerulus PNs | Suh et al. (2004), [Nature](https://doi.org/10.1038/nature02980) |
| `punishment_dan` | threat | PPL1 → MBONs | Claridge-Chang et al. (2009), [Cell](https://doi.org/10.1016/j.cell.2009.08.034) |
| `reward_dan` | reward | PAM → MBONs | Liu et al. (2012), [Nature](https://doi.org/10.1038/nature11304) |
| `courtship_song` | social | pIP10 → dPR1, TN1a, vPR9 | von Philipsborn et al. (2011), [Neuron](https://doi.org/10.1016/j.neuron.2011.01.011) |
| `backward_walk` | locomotion | MDN → LBL40, DNa13 | Bidaye et al. (2014), [Science](https://doi.org/10.1126/science.1249964); Feng et al. (2020), [Nat. Commun.](https://doi.org/10.1038/s41467-020-19936-x) |

## Lesions, double dissociation and NMF

**Do separate circuits serve reward and threat, and does that separation depend on the biological wiring?** [run_dissociation.py](scripts/run_dissociation.py) implements the proposal's 2×2 and 2×2×2 designs. Lesion A silences the outputs of mushroom body γ Kenyon cells, and vinegar is then scored on the MBONs downstream of them. Lesion B silences the outputs of the LPLC2 and LC4 visual looming neurons. Each lesion has a size-, region- and degree-matched random control. Readouts exclude every lesioned and control cell. Lesions are applied after rewiring and reuse the intact job's seed, so every deficit is a paired difference.

- **2×2 (original graph).** The double dissociation index adds lesion A's reward-minus-threat specific deficit to lesion B's threat-minus-reward deficit, after subtracting the matched controls. A crossover additionally requires each lesion to reduce its own task's response, so enhancing the other task does not count. An exact sign-flip test across seeds gives the native p-value.
- **2×2×2 (original versus shuffled).** Each wiring draw yields one index. The original is ranked among draws of all five rungs with the same Holm-corrected test as the wiring null.
- **NMF before testing.** Whole-network responses, excluding the directly driven inputs, are pooled by cell type, split into positive and negative parts and factorized with one NMF basis fitted to every graph alike. The tests are then repeated on the latent loadings. They also check whether tasks occupy distinct latent components (task separability). `run_pipeline.py --nmf` adds this check to the intact wiring analysis.

On the synthetic graph with four draws per rung, the original index was 0.00 Hz with no crossover. Removing γ KC outputs raised the toy MBON response instead of lowering it. NMF kept four components explaining 91.1% of variance. Four draws give ranks only. **On MaleCNS (calibrated drive, 8 seeds),** lesion B abolished the looming response (14.5 Hz deficit) and left vinegar unchanged (0.10 Hz, interval spans zero). Lesion A did not impair vinegar. Removing γ KC outputs *raised* the MBON response by 3.5 Hz, while looming was unchanged. This is a single dissociation, not the predicted double dissociation. The index (12.6 Hz) comes entirely from lesion B and the crossover criterion fails. Lesion B removes the stimulated inputs' outputs, so its effect is a positive control. In the NMF space, two components explained 90.6% of variance: a visual PVLP/AVLP component and an olfactory PN/lateral horn component. The two tasks were nearly orthogonal (separability 0.99). See [methods, assumptions and outputs](docs/dissociation.md).

## Run the model

Python 3.10 or newer is required. From the repository root on macOS or Linux, create an environment and run a six-pair check.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
python3 -m pytest -v
python3 scripts/run_pipeline.py --synthetic --native-only --n-seeds 2 --out-dir outputs/readme-check
```

The synthetic workflow requires no external graph files. With the default seed, expect six verified jobs and a passing response gate. Inspect `report.json` for task means, uncertainty and activity checks, `trials.csv` for individual responses, and `activations.csv` for population summaries. Use a fresh output directory for a different design.

**Repeat the three intact tasks with 100 seeds each** to estimate variability on one graph.

```bash
python3 scripts/run_pipeline.py --synthetic --native-only --n-seeds 100 --n-jobs 3 --out-dir outputs/native-100
```

**Exercise the wiring and recording tests** with four draws per rung. This small run checks execution only. For inference, use a new output directory and at least 99 draws per rung, preferably 100.

```bash
python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2 --out-dir outputs/wiring-smoke
```

**Lesion double dissociation and NMF** on the synthetic graph. The first command runs the 2×2 design on the original graph with eight seeds. The second adds four shuffled draws per rung for a 2×2×2 smoke run.

```bash
python3 scripts/run_dissociation.py --synthetic --rungs --n-seeds 8 --out-dir outputs/diss-native
python3 scripts/run_dissociation.py --synthetic --n-draws 4 --n-seeds 2 --n-jobs 4 --extra-tasks female_fly --out-dir outputs/diss-smoke
```

### Calibrate stimulus intensity on MaleCNS

Run calibration once per graph. Each task's gain is the smallest whose driven input population reaches 40 Hz with activity checks passing. The rule never looks at the readout, so it cannot favour intact wiring over rewires. Pass the JSON to either entry point.

```bash
python3 scripts/calibrate_drive.py --data-dir reference/connectome-exploration/site/public/data --n-jobs 9 --out outputs/malecns/drive_calibration.json
python3 scripts/run_pipeline.py --data-dir reference/connectome-exploration/site/public/data --native-only --n-seeds 2 \
  --experiments looming_threat vinegar female_fly --drive-calibration outputs/malecns/drive_calibration.json --n-jobs 6 --out-dir outputs/malecns/native-calibrated
```

**MaleCNS and NYU Torch.** The large binary inputs are excluded from Git. The [binary loader](src/connectome/data.py) expects `meta.json`, `neurons.bin`, `ntsign.bin` and `graph_w3.bin` together. See the [Torch guide](docs/torch-pilot.md) for packaging, account selection, job arrays, verification and retrieval. For the wiring and lesion tests, follow the [full design on Torch](docs/torch-pilot.md#full-design-on-torch-recommended). One sweep runs the whole design (five rungs × 100 draws, looming, vinegar and courtship, 2 seeds, both lesions with matched controls, NMF) and reuses its intact jobs for the complete wiring report. The reducer computes the γ KC appendix once. The 15,030-pair design uses up to 12 concurrent 32-CPU shards. Set `MAX_CONCURRENT=1` for a 32-CPU total allowance. Set a shared `SWEEP_DEADLINE` as described in the guide. Rehearse with `bash scripts/submit_sweep.sh ACCOUNT rehearse --radius R`, then run `bash scripts/submit_sweep.sh ACCOUNT full --radius R`. For anatomical context, see [Sexual dimorphism in the complete connectome of the Drosophila male central nervous system](https://pubmed.ncbi.nlm.nih.gov/41279223/) (2025 preprint).

## What the results show

| Standard task | Synthetic mean change, 100 pairs (95% bootstrap interval) | MaleCNS pilot mean change, 2 pairs |
|---|---:|---:|
| Looming threat | 2.82 Hz (2.67–2.97) | 0.000 Hz |
| Vinegar | 1.89 Hz (1.83–1.95) | 0.077 Hz |
| Courtship, both cues | 3.15 Hz (3.01–3.29) | 0.000 Hz |
| Equal-weight mean | 2.62 Hz (2.55–2.69) | 0.026 Hz |

The [aggregation code](src/connectome/aggregate.py) averages paired responses within each task and gives the three task means equal weight. It resamples paired responses within each task 2,000 times, following the fixed-task bootstrap approach in [Agarwal et al. (2021)](https://arxiv.org/abs/2108.13264). These intervals describe simulation noise on one graph. Each task must independently reach 1 Hz and pass activity checks before the pipeline proceeds.

### Two statistical questions

![Synthetic wiring scores across five nulls and vinegar onset correlations for 12 model batches and three recorded flies](docs/layer5-results.png)

- **Does wiring matter?** A separate analysis used two seeds per task and 100 draws per rung. Each rung preserves more structure, progressing from a broad shuffle through source sign, degree and strength, region pairs, and spatial proximity. The synthetic graph exceeded the first two nulls after Holm correction across five rungs. Evidence weakened once degree and strength were preserved.
- **Does the model reproduce the recording?** An exact permutation test compares odor-onset correlation scores for 12 independent five-trial model batches and three flies. The unadjusted p-value was 0.0484 and the result was sensitive to individual flies. With Holm correction across all six comparisons, no test reached 0.05.

A simulation seed, a wiring draw and a recorded fly answer different questions. Increasing the seed count cannot replace additional animals or wiring draws. See [hypotheses, calibration checks and full results](docs/hypotheses.md) for the assumptions, decision rules and reproduction commands.

## Repository guide

| Area | Start here |
|---|---|
| Graph loading, rewiring and lesions | [Data](src/connectome/data.py) · [Wiring](src/connectome/wiring.py) |
| CPU simulation and paired tasks | [Simulator](src/connectome/sim.py) · [Experiments](src/connectome/experiments.py) |
| Sweeps and analysis | [Runner](src/connectome/runner.py) · [Results](src/connectome/results.py) · [Spectra](src/connectome/spectral.py) |
| Lesions, double dissociation and latent space | [Dissociation](src/connectome/dissociation.py) · [NMF latent](src/connectome/latent.py) · [Methods](docs/dissociation.md) |
| Statistical tests and exploratory optimization | [Hypotheses](src/connectome/hypothesis.py) · [Recording comparison](src/connectome/appendix.py) · [Optimization](src/connectome/rl.py) |
| Plans and status | [Implementation plan](IMPLEMENTATION_PLAN.md) · [Progress](PROGRESS.md) |
| Reproducibility | [Tests](tests/) · [Project log](LOGS.md) |
