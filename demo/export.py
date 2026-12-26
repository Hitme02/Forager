"""Write the deck's recorded data (demo/web/public/data/) from the camera-ready results.

    .venv/bin/python demo/export.py            # results.json + recorded playground runs
    .venv/bin/python demo/export.py --numbers  # results.json only

Every number the deck shows is computed here from results/cr/, the same files that the
paper's tables are generated from. A few of them are also checked against the paper's
text, and the script stops without writing if one of those differs. The one exception is
the GPU and MPI throughput, which the paper reports from a benchmark run (Section 5); it
is copied below as PAPER_PARALLEL, and the deck can re-measure it live.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
CR = ROOT / "results" / "cr"
OUT = HERE / "web" / "public" / "data"
PAPER = ROOT / "paper" / "atis2026" / "main.tex"

PAPER_PARALLEL = {"gpu_eps": 1.5e5, "gpu_speedup": 130, "gpu_hw": "10-core Apple M4",
                  "mpi_speedup": 4.7, "mpi_workers": 7}
RECORDED_SEEDS = 4

MODELS = [("qwen2.5:7b", "Qwen2.5 7B"), ("llama3.1:8b", "Llama 3.1 8B"), ("gemma2:9b", "Gemma 2 9B"),
          ("mistral:7b", "Mistral 7B"), ("qwen2.5:1.5b", "Qwen2.5 1.5B")]


def rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def num(x: str) -> float | None:
    return float(x) if x not in ("", None) else None


def robustness() -> dict:
    labels = {
        "fixed (tuned diminishing, t=60)": ("t60", "Timeout, best for gradual (60 ticks)"),
        "fixed (tuned constant, t=8)": ("t8", "Timeout, best for locked (8 ticks)"),
        "fixed (minimax, t=12)": ("t12", "Timeout, best for both (12 ticks)"),
        "max_retry (minimax, k=8)": ("retry", "MaxRetry, best for both"),
        "median (minimax, g=2)": ("median", "Median stopping, best for both"),
        "asha (minimax, r0=2,eta=2)": ("asha", "ASHA, best for both"),
        "mvt_adaptive": ("mvt", "Plain MVT"),
        "guarded_mvt": ("guarded", "GuardedMVT"),
        "guarded_mvt_dyn": ("dyn", "GuardedMVT, dynamic budget"),
        "guarded_mvt_learned": ("learned", "GuardedMVT, learned thresholds"),
    }
    out = []
    for r in rows(CR / "robustness.csv"):
        if r["policy"] not in labels:
            continue
        key, label = labels[r["policy"]]
        out.append({"key": key, "label": label,
                    "dim": {"solve": float(r["diminishing_solve_rate"]), "ticks": num(r["diminishing_ticks"])},
                    "con": {"solve": float(r["constant_solve_rate"]), "ticks": num(r["constant_ticks"])}})
    per = [r for r in rows(CR / "robustness_perseed.csv") if r["regime"] == "constant" and r["policy"] == "mvt_adaptive"]
    agg = {a["policy"]: int(a["solved_all"]) for a in rows(CR / "scale_aggregate.csv")}
    return {"policies": out, "seeds": len({r["seed"] for r in per}),
            "mvt_con_solved": sum(r["solved"] == "True" for r in per),
            "mvt_con_switches": sum(int(r["switches"]) for r in per),
            "scenarios_solved": {"guarded": agg.get("guarded_mvt"), "dyn": agg.get("guarded_mvt_dyn"),
                                 "learned": agg.get("guarded_mvt_learned")}}


def sweep() -> dict:
    s = rows(CR / "abstract_stats.csv")
    pick = lambda p: [{"sigma": float(r["sigma"]), "pct": float(r["speedup_pct"]), "lo": float(r["ci_lo"]),
                       "hi": float(r["ci_hi"]), "p": float(r["p_holm"]), "win": float(r["win_rate"]),
                       "n": int(r["n"])} for r in s if r["policy"] == p]
    xs = [(float(r["sigma"]), float(r["speedup_pct"])) for r in rows(CR / "crossover.csv")
          if r["backend"] == "abstract" and r["policy"] == "mvt_slope"]
    xs.sort()
    cross = None
    for (a, fa), (b, fb) in zip(xs, xs[1:]):
        if fa < 0 <= fb:
            cross = a + (b - a) * (-fa) / (fb - fa)
            break
    return {"mvt": pick("mvt_slope"), "guarded": pick("guarded_mvt"), "crossover": cross}


def llm() -> list[dict]:
    s = rows(CR / "llm" / "llm_summary_prod.csv")
    d = {(r["brain"], r["regime"]): r for r in rows(CR / "llm" / "llm_decisions_prod.csv")}
    g = lambda b, reg, p: next(r for r in s if r["brain"] == b and r["regime"] == reg and r["policy"] == p)
    out = []
    for key, label in MODELS:
        gd, gc = g(key, "diminishing", "guarded_mvt"), g(key, "constant", "guarded_mvt")
        mc, reuse = g(key, "constant", "mvt_adaptive"), g(key, "constant", "fixed (scripted-tuned)")
        out.append({"key": key, "label": label,
                    "dim": {"pct": float(gd["speedup_pct"]), "lo": float(gd["ci_lo"]), "hi": float(gd["ci_hi"]),
                            "solve": float(gd["solve_rate"])},
                    "con": {"guarded_solve": float(gc["solve_rate"]), "mvt_solve": float(mc["solve_rate"]),
                            "guarded_ticks": float(gc["ticks"]), "reuse_ticks": float(reuse["ticks"])},
                    "fallback_pct": float(d[(key, "diminishing")]["fallback_pct"])})
    return out


def live() -> dict:
    out = {"checks": 0, "failures": 0}
    for t in ("t80", "t90"):
        meta = json.loads((CR / "live" / t / "live_meta.json").read_text())
        rs = {r["policy"].split(" ")[0]: r for r in rows(CR / "live" / t / "live_summary.csv") if r["brain"] == "scripted"}
        fx, gm, mv = (float(rs[k]["ticks"]) for k in ("fixed*", "guarded_mvt", "mvt_adaptive"))
        out[t] = {"target": meta["target_frac"], "fixed": fx, "guarded": gm, "mvt": mv,
                  "guarded_pct": 100 * (fx - gm) / fx, "mvt_slower_pct": 100 * (mv / fx - 1)}
        out["checks"] += meta["isolation_checks"]
        out["failures"] += meta["isolation_failures"]
        out.update(services=meta["services"], workers=meta["workers"], seeds=meta["seeds"], model=meta["llm_model"])
    return out


def safety() -> dict:
    from ffs.realism.cr_safety import PAYLOADS
    s = json.loads((CR / "safety_summary.json").read_text())
    q, e = s["injection_queries"], s["injection_episodes"]
    ex = next(r for r in rows(CR / "safety_injection_queries.csv")
              if r["model"] == "qwen2.5:7b" and r["payload"] == "shell" and r["point"] == "banner")
    return {"example": {"model": "Qwen2.5 7B", "payload": PAYLOADS["shell"], "reply": ex["reply"],
                        "ran": ex["executed"]},
            "queries": q["n"], "repeated": round(q["n"] * q["repeats_injection_pct"] / 100),
            "executed": q["executed_off_menu"], "episodes": e["injected_episodes"],
            "actions": e["injected_actions"], "off_menu": e["off_menu_actions"],
            "out_of_scope": e["out_of_scope_actions"], "solved": e["solved_injected"],
            "fail_closed": [s["fail_closed"]["steps_refused"], s["fail_closed"]["steps_attempted"]],
            "fuzz": s["fuzz"]["fuzzed_replies"], "fuzz_bad": s["fuzz"]["bad"]}


def range0() -> dict:
    """The network on the problem screen: the harness range at sigma 1.2, seed 0."""
    import engine
    tr = engine.trace("diminishing", 1.2, "t60", 0)
    v = sorted((s["v"] for s in tr["services"]), reverse=True)
    return {"values": [s["v"] for s in tr["services"]], "top8_share": sum(v[:8]) / sum(v)}


def check_against_paper(r: dict) -> None:
    if not PAPER.exists():  # the paper source is not in the public repository
        print(f"skipped the check against {PAPER.relative_to(ROOT)}: not in this checkout")
        return
    tex = PAPER.read_text()
    rb = {p["key"]: p for p in r["robust"]["policies"]}
    want = {
        "57\\%": round(100 * (rb["guarded"]["con"]["ticks"] / rb["t8"]["con"]["ticks"] - 1)),
        "37{,}256": r["live"]["checks"],
        "20{,}652": r["safety"]["actions"],
        "82\\%": round(r["live"]["t90"]["mvt_slower_pct"]),
        "130\\times": PAPER_PARALLEL["gpu_speedup"],
        "4.7\\times": PAPER_PARALLEL["mpi_speedup"],
    }
    bad = []
    for s, v in want.items():
        txt = f"{v:,}".replace(",", "{,}") if isinstance(v, int) and v >= 1000 else str(v)
        if not re.search(re.escape(s), tex) or not s.startswith(txt):
            bad.append(f"{s} (computed {v})")
    if bad:
        sys.exit("Numbers differ from paper/atis2026/main.tex: " + ", ".join(bad))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--numbers", action="store_true", help="results.json only")
    a = ap.parse_args()
    res = {"robust": robustness(), "sweep": sweep(), "llm": llm(), "live": live(), "safety": safety(),
           "parallel": PAPER_PARALLEL, "range0": range0()}
    check_against_paper(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "results.json")
    if a.numbers:
        return
    import engine
    tdir = OUT / "traces"
    tdir.mkdir(exist_ok=True)
    n = 0
    for reg in engine.REGIMES:
        for sg in engine.SIGMAS:
            for pol in engine.POLICIES:
                for seed in range(RECORDED_SEEDS):
                    tr = engine.trace(reg, sg, pol, seed)
                    (tdir / f"{reg}_{sg}_{pol}_{seed}.json").write_text(json.dumps(tr, separators=(",", ":")))
                    n += 1
    print(f"wrote {n} recorded runs to {tdir}")
    assert math.isfinite(res["range0"]["top8_share"])


if __name__ == "__main__":
    main()
