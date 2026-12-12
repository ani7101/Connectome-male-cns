# Closed-loop arena RL: plan for vinegar, female and looming

**Status: plan only. No code in this document has been written yet.** It records the design agreed in discussion and maps it onto this repository's modules, rules and measured costs. Decisions that belong to the authors are listed at the end.

## The question

The three registered experiments are open loop: a population is driven for 750 ms and a readout's firing rate is scored against a matched blank. Nothing the network does changes what it receives next. This plan closes the loop. A simulated fly walks in a 2D arena, its sensory neurons are driven by what it currently senses, its descending neurons (DNs) choose its next movement, and the movement changes the next input.

> **Does the native MaleCNS wiring approach vinegar and a female, and escape a looming object, better than its shuffled surrogates, and is its DN output easier to learn from?**

The null hypothesis is the repository's existing one: the native score is exchangeable with scores from the wiring ladder's draws. This is a behavioural version of `test_wiring_null`, not a new statistical framework.

It is distinct from [rl.py](../src/connectome/rl.py) (proposal line 10, "efficient wiring"). That module optimizes block gains of the wiring itself with an evolution strategy and keeps the open-loop readout score. This plan keeps every wiring fixed and asks what each one does in closed loop. Both can coexist.

## Three tiers: why PPO is not inside the Monte Carlo

Training one PPO agent per wiring draw is valid in principle: if every draw gets the identical procedure, "performance after training" is just another test statistic. It is not affordable at this repository's inferential draw count (100 per rung), and training-seed variance would widen the null and cost power. So optimization stays out of the Monte Carlo.

| Tier | What runs | Wirings | Optimization | Inference |
|---|---|---|---|---|
| 1. Zero-shot | Closed loop with a fixed DN → action rule | native + 100 draws × rungs 1–4 (rung 5 once its radius is fixed) | none | rank p per rung, Holm across rungs (`test_wiring_null`) |
| 2. Linear probe | Expert-driven trajectories; logistic regression from DN counts to the expert's action | same as tier 1 | one convex fit per wiring | same rank test on cross-validated balanced accuracy |
| 3. PPO | Linear readout trained with PPO on DN counts | native + 5 draws each of rung 3 and rung 4 | PPO, 3 seeds | descriptive only (learning curves), as `rl.py` already reports |

Tier 1 asks whether the wiring alone produces the behaviour. Tier 2 asks whether the wiring's DN output carries the information a linear readout needs; it is deterministic given its seeds and needs no RL. Tier 3 shows that a closed-loop learner actually learns, and how fast.

## Shared design

### Time base and loop

- One decision every 50 ms = 100 simulator steps at the repository's `dt_ms = 0.5` (`DEFAULT_SIM_CFG`).
- Per decision: arena geometry → per-neuron drive → advance the LIF state 100 steps → DN spike counts → action → new pose → reward.
- Episodes last at most 20 s (400 decisions). A timeout is `truncated=True`, never `terminated`, so value bootstrapping stays correct.

### Arena and body

- 60 × 60 mm box, fly modelled as a point with a heading. Start at (5, 5) mm with a uniformly random heading.
- Actions: forward (15 mm/s, 0.75 mm per decision), turn left, turn right (120°/s, 6° per decision), stop, and jump (looming only: 15 mm directly away from the object, 1 s cooldown). Positions are clipped to the walls.
- Approach tasks use `Discrete(4)` and looming uses `Discrete(5)`, so no action masking is needed.

### Sensory drive

The simulator drives neurons with a current amplitude (`drive_fn`), not a Poisson rate. The arena keeps that convention:

```
drive[side_mask] = calibrated_drive_amp(task) × intensity(side)      intensity ∈ [0, 1]
```

- `calibrated_drive_amp` comes from the existing `calibrate_drive` output (`outputs/malecns/drive_calibration.json`). That rule looks only at input firing, never at the readout, so it cannot favour native wiring. The same gains apply to every wiring.
- Left/right populations come from `conn.sides` (`L`/`R`). ORNs need a check: if their side label is `U`, assign side by soma x-coordinate against the midline (`conn.coords`). This is an open item.
- Background Poisson input and membrane noise stay exactly as in `DEFAULT_SIM_CFG`.

### DN readout

- DN population: all neurons whose superclass marks them as descending. The count must be verified on the binary loader; the feather annotations give 1,314.
- Observation for tiers 2 and 3: `log1p(spike count per DN over the last 50 ms)`. The policy never sees raw sensory values; otherwise it would bypass the brain.
- Zero-shot rule thresholds are set per wiring by one identical procedure: mean + 3 SD of that wiring's own DN counts during a 2 s blank (no stimulus). Thresholds are never tuned on native.

### Zero-shot rule (tier 1)

| Output | DNs | Rule |
|---|---|---|
| Walk | none (default) | Walk forward unless another rule fires |
| Turn | DNa01, DNa02 | Turn toward the side whose summed count exceeds the other side's by more than its threshold (DNa02 activity predicts ipsilateral turning: Rayshubskiy et al., 2020 preprint) |
| Stop | MDN | Stop when MDN exceeds threshold (MDN drives backward walking: Bidaye et al., 2014) |
| Jump | DNp01 | Looming only: jump if DNp01 spikes at least once in the window |

### Fairness rules

1. Reward constants and PPO hyperparameters are tuned once on the MLP baseline, then frozen before any wiring runs.
2. Episode seeds (start heading, object launch times and bearings, female path phase) are shared across wirings, so every comparison is paired (common random numbers).
3. `rush_hour_check` runs on each wiring's blank. Wirings that fail are kept and counted as exceedances, exactly as `test_wiring_null` already does.

## Task 1 · Vinegar (approach an odour source)

| Item | Plan |
|---|---|
| Source | Fixed at (55, 55) mm |
| Odour field | c(d) = exp(−d / 20 mm), evaluated separately at the left and right antenna |
| Antennae | Effective separation `s_eff` = 2 mm, perpendicular to the heading. Physical separation (~0.5 mm) gives a left/right difference under 3%, too small to steer from; the exaggeration is a documented, wiring-independent choice (open decision) |
| Inputs | `vinegar` selector: ORN_DM1 and ORN_VA2 (Semmelhack & Wang, 2009). Left/right ORNs get `drive_amp × c_side` |
| Zero-shot | Shared rule (walk, steer with DNa01/DNa02, stop with MDN) |
| Probe target | Expert turn: left / straight / right toward the source bearing (straight if \|bearing\| < 10°) |
| Success | Reaching within 3 mm of the source |

**Reward (tier 3 and MLP):**

| Term | Value |
|---|---|
| Progress | (previous distance − current distance) ÷ 0.75 mm, in [−1, 1] |
| Time cost | −0.01 per decision |
| Arrival within 3 mm | +10, `terminated` |
| Stuck at wall | −0.05 per decision while within 2 mm of a wall and moved < 1 mm in the last 1 s (= −1 per stuck second) |

The time cost removes the oscillation exploit: a step away and back nets at most about +0.005 in discounted progress and costs −0.02.

**Metrics:** success rate, time to source (s), path efficiency (straight-line distance ÷ path length), mean absolute heading error.

**Risk:** the registered vinegar task is scored on KCg/MBON, not DNs. An olfactory → DN steering path may be silent in this model. Tier 0 (below) checks this before any sweep.

## Task 2 · Female (approach a visual target)

| Item | Plan |
|---|---|
| Target | Stage 1: fixed at (55, 55) mm. Stage 2: moves on a 10 mm circle around the arena centre at 5 mm/s |
| Vision | Female modelled as a 2.5 mm disc. Angular size α = 2·atan(1.25 mm / d); bearing β relative to heading; field of view ±135° |
| Inputs | `female_fly` selector: LC10a on the side that sees the target gets `drive_amp × min(1, α / 30°)`. The pC1 arousal drive stays constant at the registered `mod_amp` |
| Zero-shot | Shared rule. pIP10 (song, von Philipsborn et al., 2011) is recorded as a diagnostic, not used for steering |
| Probe target | Expert turn toward the female (left / straight / right) |
| Success | Reaching within 3 mm of the female |

**Reward:** identical to vinegar, with distance measured to the female.

**Metrics:** success rate, time to contact, path efficiency; stage 2 adds mean absolute bearing while tracking.

**Known risk:** the calibrated MaleCNS gate already shows DNa02 and pIP10 silent under LC10a drive (courtship 0.17 Hz). Zero-shot steering on this task is therefore likely to fail for every wiring, native included. Tiers 2 and 3 read all DNs, so they can still detect a usable signal if one exists. This shares open decision 5 in [IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md#open-decisions-for-the-authors).

## Task 3 · Looming (escape approaching objects)

| Item | Plan |
|---|---|
| Objects | A new object every 2–4 s (uniform). Each starts 40 mm from the fly at a random bearing and flies in a straight line at 50 mm/s toward where the fly was at launch (not homing, so sidestepping works) |
| Hit | Object centre within 3 mm of the fly |
| Vision | Angular size θ = 2·atan(R / d) with R = 3 mm, and expansion rate θ̇ |
| Inputs | LPLC2 (size, `looming_threat` gain) and LC4 (velocity, `lc4_escape` gain) on the side facing the object (Ache et al., 2019): `drive_amp × min(1, θ / 60°)` and `drive_amp × min(1, θ̇ / θ̇_max)`, with θ̇_max = the expansion rate 100 ms before contact at 50 mm/s |
| Jump | 15 mm directly away from the object's current position (flies orient takeoff away from the threat: Card & Dickinson, 2008), 1 s cooldown |
| Zero-shot | Shared rule plus jump on any DNp01 spike |
| Probe target | Expert jump-now: 1 when time to contact < 200 ms and the jump is off cooldown, else 0 |
| Success | Surviving 20 s |

**Reward:**

| Term | Value |
|---|---|
| Object passes without contact | +1 per object |
| Hit | −10, `terminated` |
| Each jump | −0.3, so jumping continuously does not pay |
| Stuck at wall | as above |

The earlier "+1 per step farther" rule is dropped. The object moves 2.5 mm per decision and the fly at most 0.75 mm, so distance change mostly measures the object, not the action. Moving away also rewards hiding in a corner, while the real escape is a sidestep or a jump.

**Metrics:** hit rate, survival time, jump latency relative to time to contact, jumps per object.

## Tier 2 · Linear probe details

1. Drive the fly with the expert policy (not the brain) for 20 episodes per task, with the shared episode seeds. Every wiring therefore sees the identical sensory stream; only the brain differs.
2. Record (DN `log1p` counts, expert action) for every decision.
3. Fit L2-regularised logistic regression (scikit-learn, already a dependency) with 5-fold cross-validation grouped by episode. Regularisation strength is fixed from the MLP-tuning phase, not per wiring.
4. Score = cross-validated balanced accuracy. Rank native among the draws with `test_wiring_null`.

## Tier 3 · PPO details

- Library: Stable-Baselines3 PPO (PyTorch). The brain simulation dominates the cost and the policy is linear, so the library choice does not affect speed; what matters is a tested implementation of truncation, normalisation and vectorised environments. Proposed as an optional dependency (`pip install -e .[rl]` with `torch` and `stable-baselines3`) so the core test suite does not need PyTorch.

| Setting | Value |
|---|---|
| Policy / value | `net_arch=dict(pi=[], vf=[])`: linear heads on DN `log1p` counts |
| Environments | `SubprocVecEnv`, one per CPU, wrapped in `VecNormalize(norm_obs=True, norm_reward=True)` |
| Rollout | `n_steps=256` per env (8,192 transitions per update with 32 envs) |
| Optimisation | `batch_size=1024`, `n_epochs=10`, `learning_rate=3e-4`, `gamma=0.995`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01` |
| Budget | 1,000 episodes per run, 3 seeds per wiring and task |
| Wirings | native + 5 draws each of `rung3_degree_strength_swap` and `rung4_region_swap` |
| MLP baseline (upper bound) | Same PPO, `net_arch=[64, 64]`, on the raw sensory vector the brain receives (per-side intensities) |
| Lower bound | Untrained random linear readout |

Reported outputs: learning curves, final success or hit rate, episodes to 80% success. No p-values.

## Tier 0 · Readiness gate (before any sweep)

On native and on 4 draws per rung (smoke size), with calibrated drive, run 20 zero-shot and 20 expert-driven episodes per task and report per task:

- DN responsiveness: which DNs change their counts with the stimulus side or with time to contact.
- Whether any DN asymmetry follows the stimulus side (approach tasks) and whether DNp01 fires before contact (looming).
- Rush-hour guard results.

DNs are reported, never selected from these runs: choosing readouts on native and then testing native against shuffles would be circular. If a task shows no stimulus-locked DN signal in any wiring, its tier 1 result is uninformative and the report says so.

## Simulator work required

`simulate()` runs a fixed duration and does not return its state, so it cannot pause every 50 ms for an action. Its recurrent term `conn.W @ spk` also touches every edge on every step. One paired MaleCNS condition (1 s, 2,000 steps) took about 29 s, about 14.5 ms per step ([LOGS.md](../LOGS.md)). A 20 s episode would take about 10 minutes per CPU.

Planned addition to `sim.py` (Layer 2A, `simulate()` unchanged):

1. `LIFState` (v, g, adapt, ref, last spikes, RNG) with `init_state(conn, cfg, seed)` and `advance(state, conn, drive, n_steps, cfg) -> (state, counts)`.
2. A reference path that uses the same NumPy operations in the same order as `simulate()`. Test: on the synthetic graph, `advance` in 50 ms chunks with a constant drive reproduces `simulate()` spike counts exactly.
3. A fast path: event-driven propagation (add only the columns of neurons that fired, from a CSC copy) and a numba kernel for the per-neuron update and noise. numba is already a dependency. Exact equality is not expected (summation order and random streams differ), so the test is statistical: across 20 seeds, per-neuron rates correlate ≥ 0.99 with the reference and population means agree within 2%.
4. Speed gate: ≤ 1 ms per step on MaleCNS (`min_synapses=5`) on one Torch CPU. If it is not met, the sweep sizes below are cut before launch.

## Compute budget

Assumes the 1 ms per step gate (40 s of CPU per 20 s episode). Episodes that end early cost less, so these are upper bounds.

| Run | Episodes | CPU-hours | 128 CPUs |
|---|---|---|---|
| Tier 0 gate | 3 tasks × 40 × 17 wirings = 2,040 | 23 | < 1 h |
| Tier 1 zero-shot (native + 4 rungs × 100) | 3 × 50 × 401 = 60,150 | 668 | ~5 h |
| Tier 2 probe | 3 × 20 × 401 = 24,060 | 267 | ~2 h |
| Tier 3 PPO (11 wirings × 3 tasks × 3 seeds × 1,000) | 99,000 | 1,100 | ~9 h |

At the current 14.5 ms per step, tier 1 alone would need about 9,700 CPU-hours, which is why the simulator work comes first.

## Modules, tests and waves

New modules follow AGENTS.md (single purpose, ~60–150 LOC, `logging.getLogger(__name__)`, a matching `tests/test_<module>.py` on `make_synthetic_connectome`, one commit per module after the full suite passes). Layer placement: `arena.py` and `embodied.py` import Layers 0–2, so they sit in Layer 5 next to `rl.py`.

| Wave | Files | Deliverable | Gate |
|---|---|---|---|
| 11A | `sim.py`, `tests/test_sim.py` | `LIFState`, `init_state`, `advance`, fast path | exact reference parity, statistical fast parity, ≤ 1 ms/step on MaleCNS |
| 11B | `src/connectome/arena.py`, `tests/test_arena.py` | Geometry, three tasks, rewards (pure NumPy, no brain) | reward-exploit tests: oscillating, corner-hiding and jump-spamming policies each score below a simple heuristic; truncation vs termination |
| 11C | `src/connectome/embodied.py`, `tests/test_embodied.py` | Gymnasium env: sensory encoder + `advance` + DN readout, zero-shot rule, expert policies | `gymnasium.utils.env_checker.check_env` on the synthetic graph. DN selectors are parameters: MaleCNS uses DNa01/DNa02/MDN/DNp01, the synthetic graph maps them to its `DN_approach` and `DN_escape` cells (`LPLC2`, `LC10a`, `ORN_vinegar` also exist there) |
| 11D | `scripts/train_arena_mlp.py` | MLP PPO baseline; freeze reward constants and hyperparameters | MLP reaches ≥ 80% success on all three tasks |
| 11E | `scripts/run_arena.py`, runner integration | Tier 0 gate on MaleCNS, then tiers 1–2 as Torch sweeps (`submit_sweep.sh` pattern) | tier 0 report reviewed by the authors |
| 11F | `scripts/train_arena_ppo.py` | Tier 3 PPO subset | learning curves and report |
| 11G | README, `docs/rl-arena.md`, PROGRESS, LOGS | Results and methods | — |

## Open decisions for the authors

1. **Embodiment route (G3).** This 2D kinematic arena is an embodiment layer that stays inside the MuJoCo exclusion. Approve it as the G3 route and as a new proposal line (Layer 5C), or keep RL limited to `rl.py`.
2. **PyTorch dependency.** Add `torch` and `stable-baselines3` as an optional `rl` extra for tier 3 only.
3. **Vinegar cue strength.** Confirm the 2 mm effective antenna separation, or choose another bilateral cue (e.g. a steeper plume).
4. **Female readout.** DNa02 and pIP10 are silent under LC10a drive. Keep the task with the risk stated, or choose a literature-backed steering readout first (shares Phase 2 decision 5).
5. **ORN sides.** Confirm the coordinate-based left/right split if the binary data leaves ORN sides unlabelled.
6. **Wiring source.** Tier 1 uses the repository ladder (`connectome.wiring`, rungs 1–4 now, 5 after the radius decision). The standalone `wiring` package (`degree`, `region`) needs an adapter to `connectome.types.Connectome` (transpose to post × pre; sign and cutoff conventions differ) before it can be used here.

## References

- Ng, Harada & Russell (1999), Policy invariance under reward transformations, *ICML* (progress shaping).
- Semmelhack & Wang (2009), *Nature* (DM1, VA2 and vinegar attraction).
- Ache et al. (2019), *Current Biology* (LPLC2 size and LC4 velocity onto the giant fiber).
- Card & Dickinson (2008), *Current Biology* (takeoff directed away from a looming stimulus).
- Bidaye et al. (2014), *Science* (MDN and backward walking).
- Rayshubskiy et al. (2020), bioRxiv preprint (DNa02 and steering in walking flies).
- von Philipsborn et al. (2011), *Neuron* (pIP10 and courtship song).
- Ribeiro et al. (2018), *Cell* (LC10 and directed courtship).
