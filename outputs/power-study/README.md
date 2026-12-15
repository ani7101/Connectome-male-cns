# Power study and result tables

Result tables behind every number in LOGS.md (2026-12-13 entries) and PR #9. Large per-job tables (`latent.csv`, `deficits.csv`) are stored with Git LFS: run `git lfs pull` after cloning.

## Analysis outputs

Written by `scripts/power_study.py`.

| Folder | Runs analysed |
|---|---|
| `./` | Every run before the confirmatory rerun (`--pool full-100-reanalysis full-1000`, native = `native-12seeds`) |
| `confirm/` | `full-1000`, `confirm-h1`, `confirm-lesion` (`--pool full-1000 confirm-lesion`, native = `confirm-native32`) |

| File | Contents |
|---|---|
| `mc_tests.csv` | Per run, test and rung: exceedances, π̂ with Clopper–Pearson 95% CI, Monte Carlo p, Holm p, Holm decision, relevance verdict, raw difference and Glass's Δ with bootstrap CIs |
| `mc_power.csv` | Holm power vs number of draws (point, at the upper CI of π, and assurance) |
| `native_seeds.csv` | Per-seed native lesion statistics: mean, SD, d_z, t and bootstrap CIs, sign-flip p |
| `seed_power.csv` | Sign-flip power vs number of native seeds |
| `native_shift.csv` | The multi-seed native DDI (and CI bounds) re-ranked among each run's shuffled DDIs. The `12-seed` label refers to the `--native12` run, which is 32 seeds in `confirm/` |
| `calibration.csv` | Known-null calibration: false-positive rate CI, uniformity, power of the checks |
| `appendix.csv` | Simulated vs recorded γ KC: effect sizes, CIs, power vs number of flies |

## Run data (`data/`)

Report and per-graph tables copied from each sweep's output folder.

| Folder | Run |
|---|---|
| `rehearsal-4draws` | 4-draw rehearsal |
| `full-100-original-guard` | 100 draws per rung, original activity guard |
| `full-100-reanalysis` | Same simulations, pre-registered 200-cell guard and two-task H1 |
| `full-1000` | 1,000 draws per rung |
| `native-12seeds`, `handoff-native` | Native lesion runs (12 seeds; earlier handoff run) |
| `confirm-h1` | Confirmatory run A: H1 + NMF separability, 5,000 draws per rung, seed 20261213 |
| `confirm-lesion` | Confirmatory run B: lesion DDI, 1,000 draws per rung × 4 seeds, seed 20261213 |
| `confirm-native32` | Confirmatory run C: native lesion test, 32 seeds |
| `appendix-*.json` | γ KC appendix reports (original, re-analysis, 1,000-draw run) |

Reproduce, from the repository root:

```bash
D=outputs/power-study/data
python3 scripts/power_study.py --runs $D/full-1000 $D/confirm-h1 $D/confirm-lesion --pool full-1000 confirm-lesion --native12 $D/confirm-native32 --out outputs/power-study/confirm
```
