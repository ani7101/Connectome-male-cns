# Generalist weight-gain models (base MaleCNS connectome)

These are the three best checkpoints of one model trained jointly on looming, female fly (courtship) and vinegar, ranked by validation reward. They come from `scripts/rl_base_weights.py train` on the MaleCNS graph (165,122 neurons and 6,206,071 edges at ≥ 5 synapses) with `config/malecns_drive_calibration.json`.

Each file holds one log2 gain per (sending group → receiving group) block of synapses: 242 trainable blocks that together cover every synapse. The gains are clipped to ×0.5–×2. Applying a model multiplies a block's weights by its gain and keeps every synapse and every sign.

| File | Iteration | Validation reward (base 0.50) | Training reward | Deviation (synapse-weighted mean \|log2 gain\|) |
|---|---|---|---|---|
| `generalist_top1.json` | 30 | 0.965 | 0.965 | 0.141 |
| `generalist_top2.json` | 27 | 0.963 | — | 0.147 |
| `generalist_top3.json` | 24 | 0.959 | — | 0.163 |

## Using a model in another experiment

```python
import sys
sys.path.insert(0, "scripts")
from rl_base_weights import load_graph, load_model

# also applies the calibrated stimulus drive to the registered experiments, as in training
conn, sim_cfg = load_graph({"synthetic": False, "data_dir": "<MaleCNS binary dir>",
                            "calibration": "config/malecns_drive_calibration.json", "duration_ms": None})
tuned = load_model("models/rl_base/generalist_top1.json", conn)   # a new Connectome; conn is unchanged
```

`load_model` refuses any graph whose wiring fingerprint differs from the one stored in the file (`3b2110f0…77e8`), so a model only loads on the exact MaleCNS graph it was trained on. The tuned connectome's `meta["mode"]` is `"rl_weight_tuned"`.

## Held-out test (8 unseen seeds, calibrated drive)

Response kept = tuned ΔHz ÷ base ΔHz, with a 95% bootstrap CI over seeds. Tasks whose base response is under 1 Hz show ΔHz only, because a ratio to a near-zero base is meaningless.

| Task | Split | Base ΔHz | top1 | top2 | top3 |
|---|---|---|---|---|---|
| Looming | trained | 13.2 | ×10.9 [9.4, 13.1] | ×9.5 | ×8.3 |
| Female fly | trained | −0.17 | 3.96 Hz | 4.25 Hz | 3.67 Hz |
| Vinegar | trained | 2.40 | ×1.90 [1.83, 1.96] | ×2.06 | ×2.19 |
| LC4 escape | unseen | 191.5 | ×1.28 [1.23, 1.36] | ×1.40 | ×1.30 |
| CO₂ avoidance | unseen | 9.50 | **×0.28 [0.19, 0.35]** | ×0.23 | ×0.23 |
| Courtship song | unseen | 12.8 | **×0.71 [0.63, 0.79]** | ×0.70 | ×0.85 |
| Backward walk | unseen | 2.47 | ×2.10 [1.56, 3.76] | ×1.91 | ×1.80 |
| Reward DAN | unseen | 0.86 | 2.33 Hz | 2.29 Hz | 2.08 Hz |
| Punishment DAN | unseen | 0.52 | 0.67 Hz | 0.78 Hz | 0.43 Hz |

All tuned graphs passed the activity check on every task and seed.

**Caveat:** the models do not preserve every unseen behaviour. CO₂ avoidance loses about three quarters of its response, and courtship song about a quarter. The single-task female-fly specialist silences CO₂ avoidance completely (×0.00), so the loss comes mostly from the part of the model that raises the female-fly response. Read the unseen-task results before reusing a model for a behaviour outside the three it was trained on. The full comparison with the specialists and the random control is in `docs/rl-base/test_summary.csv`, with figures in `docs/rl-base/`.

## Status (2026-12-14)

- **These are v1 models.** Their reward had no upper bound on the trained tasks, so looming overshoots (×10.9).
- **They load unchanged with the v2 `scripts/rl_base_weights.py`.** `load_model` reads each file's own groups and gain limit.
- **The v2 pilot models (matched band reward) are not stored here.** None met every pre-stated criterion. See the 2026-12-13 and 2026-12-14 entries in `LOGS.md`, and `docs/rl-base/pilot-v2/` and `docs/rl-base/vs-shuffle/`.
- **In the random vs native vs RL comparison** (`scripts/rl_vs_shuffle.py`), `generalist_top1` responds far more than native. Its task performance is still below native's.
