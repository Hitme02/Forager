"""Measure the parallel parts of Forager on this machine, for the PAGP course deck.

Writes demo/web/public/data/pagp.json. Every number on the deck's parallel screens comes from
here, so they describe the machine the talk runs on:

  * python   - the sequential Python engine, one episode at a time (the paper's baseline)
  * batch    - the tensor simulator (ffs/gpu/batch_sim.py) at growing batch sizes, on the GPU
               (MPS or CUDA) and, with the same code, on the CPU
  * sweep    - a whole tuned heterogeneity sweep on the GPU, and the result it reproduces
  * cuda     - the hand-written Numba kernel (ffs/gpu/cuda_kernel.py), run in Numba's CUDA
               simulator when there is no NVIDIA GPU: a correctness check, not a timing
  * mpi      - the MPI manager-worker pool (ffs/mpi/worker_pool.py) at several rank counts

    .venv/bin/python demo/pagp_bench.py              # everything, about 3 minutes
    .venv/bin/python demo/pagp_bench.py --skip-mpi   # without mpirun
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "demo" / "web" / "public" / "data" / "pagp.json"
PY = sys.executable

MVT_BATCH = {"type": "mvt", "half_life": 8.0, "min_samples": 3, "hysteresis": 0.05}
MVT_ENGINE = {"type": "mvt", "estimator": "recent_slope", "estimator_kw": {"half_life": 8.0},
              "min_samples": 3, "hysteresis": 0.05}
GPU_SIZES = [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
CPU_SIZES = [64, 256, 1024, 4096, 16384, 65536, 262144]
MPI_RANKS = [1, 2, 3, 4, 5, 6, 8, 10]


def sh(cmd: list[str], env=None) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env, check=True).stdout


def machine() -> dict:
    def sysctl(k):
        try:
            return sh(["sysctl", "-n", k]).strip()
        except Exception:
            return ""
    import torch
    return {"chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
            "cores": int(sysctl("hw.ncpu") or os.cpu_count() or 0),
            "p_cores": int(sysctl("hw.perflevel0.physicalcpu") or 0),
            "e_cores": int(sysctl("hw.perflevel1.physicalcpu") or 0),
            "torch": torch.__version__, "torch_threads": torch.get_num_threads()}


def python_rate(seconds: float = 4.0) -> float:
    from ffs.experiments.camera_ready import abstract_episode
    abstract_episode(MVT_ENGINE, 0.9, 0)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        abstract_episode(MVT_ENGINE, 0.9, n)
        n += 1
    return n / (time.perf_counter() - t0)


def batch_curve(device_name: str, sizes: list[int], repeats: int = 3) -> list[dict]:
    import torch
    from ffs.gpu.batch_sim import BatchConfig, simulate
    dev = torch.device(device_name)

    def sync():
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    simulate(MVT_BATCH, BatchConfig(n_episodes=1024), device=dev, seed=0)
    sync()
    rows = []
    for b in sizes:
        cfg = BatchConfig(n_episodes=b, n_workers=8, sigma=0.9, target_yield=120.0)
        simulate(MVT_BATCH, cfg, device=dev, seed=0)          # warm-up at this size
        sync()
        best, steps, slowest = 0.0, 0, 0
        for r in range(repeats):
            sync()
            t0 = time.perf_counter()
            res = simulate(MVT_BATCH, cfg, device=dev, seed=1 + r)
            sync()
            eps = b / (time.perf_counter() - t0)
            if eps > best:
                # the batch stops at the first multiple of 128 steps where every run is done
                slowest = int(res["tto"].max())
                best, steps = eps, -(-slowest // 128) * 128
        rows.append({"batch": b, "eps": round(best), "slowest": slowest, "steps": steps})
        print(f"  {device_name:4s} batch {b:>8}: {best:>10,.0f} episodes/s  (slowest run {slowest}, ran {steps} steps)")
    return rows


def gpu_sweep(device_name: str, episodes: int = 16384) -> dict:
    import torch
    from ffs.gpu.run_gpu import TIMEOUTS, sweep
    dev = torch.device(device_name)
    levels = [0.0, 0.3, 0.6, 0.9, 1.2]
    t0 = time.perf_counter()
    df = sweep(levels, episodes, 8, dev)
    if dev.type == "mps":
        torch.mps.synchronize()
    secs = time.perf_counter() - t0
    n = len(levels) * (len(TIMEOUTS) + 1) * episodes
    pts = [{"sigma": float(r.heterogeneity), "pct": round(float(r.mvt_speedup_pct), 1),
            "timeout": int(r.tuned_timeout)} for r in df.itertuples()]
    print(f"  sweep: {n:,} episodes in {secs:.1f}s  " + "  ".join(f"{p['sigma']}:{p['pct']:+.1f}%" for p in pts))
    return {"episodes": n, "seconds": round(secs, 1), "per_level": episodes,
            "configs": len(levels) * (len(TIMEOUTS) + 1), "points": pts}


CUDA_CHECK = r"""
import json, warnings
warnings.simplefilter("ignore")
import torch
from ffs.gpu.cuda_kernel import CudaConfig, simulate_cuda
from ffs.gpu.batch_sim import BatchConfig, simulate
fixed = {"type": "fixed_timeout", "timeout": 20.0}
mvt = {"type": "mvt", "half_life": 8.0, "min_samples": 3, "hysteresis": 0.05}
out = []
for s in (0.0, 1.2):
    c = CudaConfig(n_episodes=64, n_workers=8, sigma=s, target_yield=120.0, max_ticks=400)
    a, b = simulate_cuda(fixed, c, seed=1), simulate_cuda(mvt, c, seed=1)
    k = BatchConfig(n_episodes=8192, n_workers=8, sigma=s, target_yield=120.0, max_ticks=400)
    x = simulate(fixed, k, device=torch.device("cpu"), seed=1)
    y = simulate(mvt, k, device=torch.device("cpu"), seed=1)
    out.append({"sigma": s,
                "cuda_pct": round(100 * (a["mean_tto"] - b["mean_tto"]) / a["mean_tto"], 1),
                "torch_pct": round(100 * (x["mean_tto"] - y["mean_tto"]) / x["mean_tto"], 1)})
print(json.dumps(out))
"""


def cuda_check() -> dict:
    from numba import cuda
    real = False
    try:
        real = cuda.is_available()
    except Exception:
        pass
    env = dict(os.environ)
    if not real:
        env["NUMBA_ENABLE_CUDASIM"] = "1"
    pts = json.loads(sh([PY, "-W", "ignore", "-c", CUDA_CHECK], env=env).strip().splitlines()[-1])
    mode = "nvidia" if real else "simulator"
    print(f"  cuda ({mode}): " + "  ".join(f"σ={p['sigma']}: kernel {p['cuda_pct']:+.1f}% / tensors {p['torch_pct']:+.1f}%" for p in pts))
    return {"mode": mode, "episodes": 64, "points": pts}


def mpi_scaling(seeds: int = 1000, repeats: int = 3) -> dict:
    rows = []
    for n in MPI_RANKS:
        rates = []
        for _ in range(repeats):
            cmd = [PY, "-m", "ffs.mpi.worker_pool", "--quiet", "--seeds", str(seeds)]
            if n > 1:
                cmd = ["mpirun", "-np", str(n), "--oversubscribe"] + cmd
            out = sh(cmd)
            m = re.search(r"\(([\d,]+) eps/s\)", out)
            rates.append(float(m.group(1).replace(",", "")))
        rows.append({"ranks": n, "workers": max(1, n - 1), "eps": round(statistics.median(rates))})
    base = rows[0]["eps"]
    for r in rows:
        r["speedup"] = round(r["eps"] / base, 2)
        print(f"  mpi ranks {r['ranks']:>2} ({r['workers']} workers): {r['eps']:>6,} episodes/s  {r['speedup']:.2f}x")
    return {"episodes": 2 * 5 * seeds, "repeats": repeats, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-mpi", action="store_true")
    args = ap.parse_args()

    import torch
    from ffs.gpu.batch_sim import pick_device
    gpu = pick_device("auto").type
    old = json.loads(OUT.read_text()) if OUT.exists() else {}

    print("machine …")
    out = {"measured": time.strftime("%Y-%m-%d"), "machine": machine(), "gpu_device": gpu}
    print("python engine …")
    out["python_eps"] = round(python_rate())
    print(f"  python: {out['python_eps']:,} episodes/s")
    print("tensor simulator …")
    out["gpu_curve"] = batch_curve(gpu, GPU_SIZES) if gpu != "cpu" else []
    out["cpu_curve"] = batch_curve("cpu", CPU_SIZES)
    print("GPU sweep …")
    out["sweep"] = gpu_sweep(gpu)
    print("CUDA kernel …")
    out["cuda"] = cuda_check()
    if args.skip_mpi:
        out["mpi"] = old.get("mpi")
    else:
        print("MPI …")
        out["mpi"] = mpi_scaling()
    out["paper"] = {"gpu_eps": 1.5e5, "gpu_speedup": 130, "mpi_speedup": 4.7, "mpi_workers": 7}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
