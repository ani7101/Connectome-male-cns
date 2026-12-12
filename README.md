# Male fly connectome experiments

**Does the wiring of a fly’s nervous system change how it responds to a looming object, a food odor, or a potential mate?** This project runs paired stimulus and blank trials in a spiking neural network, compares intact wiring with constrained rewires, and tests a simulated vinegar response against published fly recordings.

[Explore FlyScope](#explore-flyscope) · [Run the model](#run-the-model) · [Experiments and papers](#experiments-and-papers) · [Results](#what-the-results-show) · [NYU Torch guide](docs/torch-pilot.md)

**Current evidence.** The interactive simulations use a 150-neuron synthetic network. Only the vinegar imaging view includes biological recordings. In a separate two-seed MaleCNS pilot, all three responses fell below the project’s 1 Hz readiness threshold. Interpret the current results as a test of the workflow. The pilot is insufficient to draw conclusions about biological wiring or lesion effects.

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

**MaleCNS and NYU Torch.** The large binary inputs are excluded from Git. The [binary loader](src/connectome/data.py) expects `meta.json`, `neurons.bin`, `ntsign.bin` and `graph_w3.bin` together. See the [Torch guide](docs/torch-pilot.md) for packaging, account selection, job arrays, verification and retrieval. For anatomical context, see [Sexual dimorphism in the complete connectome of the Drosophila male central nervous system](https://pubmed.ncbi.nlm.nih.gov/41279223/) (2025 preprint).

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
| Statistical tests and exploratory optimization | [Hypotheses](src/connectome/hypothesis.py) · [Recording comparison](src/connectome/appendix.py) · [Optimization](src/connectome/rl.py) |
| Reproducibility | [Tests](tests/) · [Project log](LOGS.md) |
