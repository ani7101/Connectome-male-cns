"""Layer 5B. One-step, sign-preserving search for efficient wiring."""

import logging
from dataclasses import replace

import gymnasium as gym
import numpy as np

from connectome.experiments import DEFAULT_SIM_CFG, run_experiment
from connectome.runner import DEFAULT_EXPERIMENTS
from connectome.sim import SimConfig
from connectome.types import Connectome
from connectome.wiring import REWIRING_MODES, make_exchangeable_draws

logger = logging.getLogger(__name__)


class WiringOptEnv(gym.Env):
    """Choose gains in [0, 2] on occupied (source, target) region blocks.

    Gains below 0.25 prune a block. Simulation noise is fixed across actions
    by the constructor seed. One action ends an episode.
    """

    def __init__(self, conn: Connectome, *, radius: float, sim_cfg: SimConfig = DEFAULT_SIM_CFG,
                 penalty: float = 1.0, seed: int = 0):
        if conn.coords is None or not np.isfinite(radius) or radius < 0:
            raise ValueError("Spatial comparison requires coordinates and a finite nonnegative radius")
        if not np.isfinite(penalty) or penalty < 0 or not conn.W.nnz:
            raise ValueError("Require a nonnegative finite penalty and a nonempty graph")
        if conn.meta.get("mode", "standard") != "standard" or "lesion_mode" in conn.meta:
            raise ValueError("Expected intact standard wiring")
        self.conn, self.radius, self.sim_cfg = conn, radius, sim_cfg
        self.penalty, self.sim_seed = penalty, seed
        names, region = np.unique(conn.regions, return_inverse=True)
        rows, cols = conn.W.nonzero()
        codes = region[cols] * names.size + region[rows]
        blocks, self._index = np.unique(codes, return_inverse=True)
        self.blocks = tuple((names[c // names.size], names[c % names.size]) for c in blocks)
        self.action_space = gym.spaces.Box(0., 2., shape=(len(blocks),), dtype=np.float32)
        self.observation_space = gym.spaces.Box(0., 2., shape=(len(blocks),), dtype=np.float32)
        self._baseline = {
            name: run_experiment(conn, name, seed, sim_cfg, require_inputs=True, enforce_rush_hour=True)
            for name in DEFAULT_EXPERIMENTS
        }
        if any(r.stimulus.meta["n_readout"] == 0 for r in self._baseline.values()):
            raise ValueError("All experiments require readout neurons")
        logger.info("Wiring search blocks=%d edges=%d seed=%d", len(blocks), conn.W.nnz, seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.ones(self.action_space.shape, dtype=np.float32), {}

    def transform(self, action) -> Connectome:
        """Apply a block mask and nonnegative gains to an independent sparse copy."""
        gains = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(gains):
            raise ValueError("Expected one finite gain in [0, 2] per block")
        matrix = self.conn.W.copy()
        matrix.data = matrix.data * np.where(gains < 0.25, 0, gains)[self._index]
        return replace(self.conn, W=matrix, meta={**self.conn.meta, "mode": "optimized"})

    def evaluate(self, graph: Connectome) -> dict:
        """Return reward in Hz, or a penalty below the attainable range for failed guards."""
        results = self._baseline if graph is self.conn else {
            name: run_experiment(graph, name, self.sim_seed, self.sim_cfg, baseline=base)
            for name, base in self._baseline.items()
        }
        scores = {name: res.stimulus.meta["readout_delta_hz"] for name, res in results.items()}
        passed = all(res.stimulus.meta["rush_hour"]["passed"] for res in results.values())
        fraction = graph.W.nnz / self.conn.W.nnz
        score = float(np.mean(list(scores.values())))
        reward = score - self.penalty * fraction if passed else -1000 / self.sim_cfg.dt_ms - self.penalty - 1
        logger.debug("Wiring reward=%g active_fraction=%.3f passed=%s", reward, fraction, passed)
        return {"reward": reward, "active_fraction": fraction, "task_score": score,
                "per_experiment": scores, "rush_hour_passed": passed}

    def step(self, action):
        info = self.evaluate(self.transform(action))
        return np.array(action, dtype=np.float32), info["reward"], True, False, info


def train_efficient_wiring(env: WiringOptEnv, steps=40, pop_size=12, seed=0) -> dict:
    """Elitist Gaussian evolution strategy, then one held-out noise seed for all comparisons.

    Each rung supplies a single diagnostic draw. These comparisons are descriptive.
    """
    for value in (steps, pop_size):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("steps and pop_size must be positive integers")
    rng = np.random.default_rng(seed)
    initial = rng.uniform(0, 2, env.action_space.shape).astype(np.float32)
    center = initial
    best = np.ones_like(initial)
    best_reward = env.evaluate(env.conn)["reward"]
    for generation in range(steps):
        candidates = rng.normal(center, 0.35, (pop_size, len(center))).clip(0, 2).astype(np.float32)
        if generation == 0:
            candidates[0] = initial
        rewards = []
        for action in candidates:
            env.reset()
            rewards.append(env.step(action)[1])
        elite = np.argsort(rewards)[-max(1, pop_size // 4):]
        center = candidates[elite].mean(axis=0)
        if rewards[elite[-1]] > best_reward:
            best, best_reward = candidates[elite[-1]].copy(), rewards[elite[-1]]
        logger.info("ES generation=%d best_reward=%g", generation + 1, best_reward)

    held = WiringOptEnv(env.conn, radius=env.radius, sim_cfg=env.sim_cfg,
                        penalty=env.penalty, seed=env.sim_seed + 1)
    learned = env.transform(best)
    rungs = {}
    for mode in REWIRING_MODES:
        if mode != "standard":
            draw, = make_exchangeable_draws(env.conn, mode, 1, seed=int(rng.integers(2**31)), radius=env.radius)
            rungs[mode] = held.evaluate(draw)
    return {"connectome": learned, "action": best, "training_reward": best_reward,
            "evaluation_seed": held.sim_seed, "initial": held.evaluate(env.transform(initial)),
            "learned": held.evaluate(learned), "standard": held.evaluate(env.conn), "rungs": rungs}
