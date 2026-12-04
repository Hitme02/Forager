"""Backend logic for the Forager presentation.

Two things run live:

  trace()  one episode of the agent harness (the paper's Table 2 setting: 40 services,
           8 workers, switch cost 5, coverage target 0.5) recorded tick by tick, so the
           deck can animate it. The scheduler, the policies and the range are the
           production code in `ffs/`; only a snapshot hook is added.
  gpu()    the batched GPU simulator against the sequential Python engine, measured now.

`demo/export.py` calls trace() for the recorded fallback the deck uses when this server
is not running.
"""

from __future__ import annotations

import csv
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ffs.experiments.camera_ready import TIERB_CAP
from ffs.realism.cyber_range import RangeConfig, make_mock_range
from ffs.realism.run_tierb import GUARDED, MVT_ADAPTIVE
from ffs.scheduler.engine import EngineConfig, Scheduler
from ffs.scheduler.policies import make_policy

ROOT = Path(__file__).resolve().parent.parent
REGIMES = ("diminishing", "constant")
SIGMAS = (0.0, 0.6, 1.2)
SEEDS = 20                  # the paper's 20 harness seeds
MAX_FRAMES = 320            # frames kept for the animation; the episode itself runs to the end
POLICIES = ("tuned", "t8", "t60", "guarded", "mvt")


@lru_cache(maxsize=1)
def tuned_timeouts() -> dict[tuple[str, float], int]:
    """Per-scenario tuned timeout from the camera-ready run (results/cr/tierb_tuned.csv)."""
    out = {}
    with open(ROOT / "results/cr/tierb_tuned.csv") as f:
        for r in csv.DictReader(f):
            if r["family"] == "fixed":
                out[(r["regime"], float(r["sigma"]))] = int(r["best"].split("=")[1])
    return out


def policy_spec(key: str, regime: str, sigma: float) -> tuple[dict, str]:
    if key == "tuned":
        t = tuned_timeouts()[(regime, sigma)]
        return {"type": "fixed_timeout", "timeout": float(t)}, f"Best timeout ({t} ticks)"
    if key in ("t8", "t60"):
        t = int(key[1:])
        return {"type": "fixed_timeout", "timeout": float(t)}, f"Timeout {t} ticks"
    if key == "guarded":
        return dict(GUARDED), "Forager (GuardedMVT)"
    if key == "mvt":
        return dict(MVT_ADAPTIVE), "Plain MVT"
    raise ValueError(f"unknown policy {key!r}")


class _Tracing(Scheduler):
    """The production scheduler plus a snapshot each time it checks the objective.

    `Scheduler.run` checks the objective once before the first tick and once per tick after
    every worker has acted and before any abandonment decision, so each snapshot is one
    frame: where every worker is and what every service has yielded so far."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.frames: list[dict] = []
        self._last = [0.0] * len(self.env.patches)
        self._open = [False] * len(self.env.patches)
        check = self.env.objective_met

        def hooked() -> bool:
            met = check()
            if len(self.frames) < MAX_FRAMES:
                self._snap()
            return met

        self.env.objective_met = hooked  # instance attribute shadows the method

    def _snap(self) -> None:
        w = [(x.patch.patch_id if x.state == "working" and x.patch is not None else -1)
             for x in self.workers]
        changed, opened = [], []
        for b in self.env.patches:
            v = round(b.collection_value, 2)
            if v != self._last[b.patch_id]:
                self._last[b.patch_id] = v
                changed.append([b.patch_id, v])
            if b.service.access_gained and not self._open[b.patch_id]:
                self._open[b.patch_id] = True
                opened.append(b.patch_id)
        self.frames.append({"w": w, "c": changed, "o": opened})


def trace(regime: str, sigma: float, policy: str, seed: int) -> dict:
    if regime not in REGIMES:
        raise ValueError(f"unknown target kind {regime!r}")
    sigma = float(sigma)
    if sigma not in SIGMAS:
        raise ValueError(f"spread must be one of {SIGMAS}")
    seed = int(seed)
    if not 0 <= seed < SEEDS:
        raise ValueError(f"seed must be 0 to {SEEDS - 1}")
    spec, label = policy_spec(policy, regime, sigma)
    # identical to camera_ready.tierb_episode, which produced Table 2
    cfg = RangeConfig(switch_cost=5.0, max_ticks=TIERB_CAP, objective="coverage", target_frac=0.5)
    rng_env = make_mock_range(cfg, n_services=40, flag_services=2, sigma=sigma, regime=regime,
                              burst_p=1.0, seed=seed)
    services = [{"v": round(float(b.service.max_value), 2)} for b in rng_env.patches]
    sch = _Tracing(rng_env, make_policy(spec), EngineConfig(n_workers=8, entry_window=5),
                   np.random.default_rng(1000 + seed))
    r = sch.run()
    return {
        "regime": regime, "sigma": sigma, "policy": policy, "label": label, "seed": seed,
        "switch_cost": 5, "cap": TIERB_CAP,
        "services": services, "target": round(rng_env.target_value, 2),
        "total": round(rng_env.total_value, 2),
        "result": {"solved": bool(r.solved), "ticks": int(r.ticks), "switches": int(r.n_switches)},
        "frames": sch.frames,
    }


# --------------------------------------------------------------------------- #
# GPU against the sequential engine, measured on this machine
# --------------------------------------------------------------------------- #
_gpu_lock = threading.Lock()


def gpu() -> dict:
    with _gpu_lock:                      # one benchmark at a time
        import torch

        from ffs.experiments.camera_ready import abstract_episode
        from ffs.gpu.batch_sim import BatchConfig, pick_device, simulate

        dev = pick_device("auto")

        def sync() -> None:
            if dev.type == "mps":
                torch.mps.synchronize()
            elif dev.type == "cuda":
                torch.cuda.synchronize()

        mvt = {"type": "mvt", "half_life": 8.0, "min_samples": 3, "hysteresis": 0.05}
        simulate(mvt, BatchConfig(n_episodes=4096, n_workers=8, sigma=0.9), device=dev, seed=0)
        sync()                           # warm-up: kernels compiled, memory allocated
        batch = 262144 if dev.type != "cpu" else 16384
        cfg = BatchConfig(n_episodes=batch, n_workers=8, sigma=0.9, target_yield=120.0)
        t0 = time.perf_counter()
        simulate(mvt, cfg, device=dev, seed=1)
        sync()
        gpu_s = time.perf_counter() - t0

        spec = {"type": "mvt", "estimator": "recent_slope", "estimator_kw": {"half_life": 8.0},
                "min_samples": 3, "hysteresis": 0.05}
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            abstract_episode(spec, 0.9, n)
            n += 1
        cpu_s = time.perf_counter() - t0
        g, c = batch / gpu_s, n / cpu_s
        return {"device": dev.type, "gpu_eps": round(g), "cpu_eps": round(c),
                "speedup": round(g / c, 1), "batch": batch, "gpu_s": round(gpu_s, 2),
                "cpu_episodes": n}
