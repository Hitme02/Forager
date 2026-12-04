<p align="center">
  <img src="docs/banner.png" alt="Forager: knowing when to walk away. Foraging-based scheduling for parallel penetration-testing agents." width="100%">
</p>

<h3 align="center">Knowing When to Walk Away: Foraging-Based Frontier Scheduling<br>for Parallel Autonomous Penetration-Testing Agents</h3>

<p align="center">
  Manas M. N. · Chhavi Pareek · Hitarth Mehra · Chetan M. Patil<br>
  <sub>Department of Computer Science and Engineering, R.V. College of Engineering, Bengaluru</sub>
</p>

<p align="center">
  <b>Accepted at ATIS 2026</b> · 16th International Conference on Applications and Techniques in Information Security
</p>

<p align="center">
  <a href="paper/atis2026/main.pdf"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="docs/forager-demo.mp4"><b>Demo video</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#reproduce-the-paper"><b>Reproduce</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Cite</b></a>
</p>

---

Security-testing agents now run as a team: many agents, each working on a different part of a
network. Each one keeps facing the same question: **stay here, or move on?** Today the answer is a
fixed timeout, which ignores how good the alternatives are.

Forager borrows its answer from ecology. A bee leaves a flower when the flower gives less than the
average it would get elsewhere (Charnov's Marginal Value Theorem, MVT). Forager applies that rule to
agents, and adds a guard for the targets where the rule breaks down.

<p align="center">
  <a href="docs/forager-demo.mp4"><img src="docs/demo.gif" alt="Two copies of one network: agents with a 60-step time limit sit stuck on locked services, while Forager's agents move on and finish sooner." width="88%"></a>
</p>
<p align="center">
  <sub>The same network, worked under a fixed time limit (left) and by Forager (right). Red agents are stuck. Click for the full demo.</sub>
</p>

## How it works

Every branch of the attack surface is a *patch* that pays out less the longer it is worked. An agent
compares what its branch pays now, $g'(c)$, with what the rest of the network would pay after the
cost of switching, $R$. Both are estimated while the agents run.

```mermaid
flowchart LR
  A["Agent works<br/>a branch"] --> B{"Did it pay well,<br/>then decline?"}
  B -- yes --> C{"Paying less<br/>than the rest?<br/>g′(c) ≤ R"}
  C -- yes --> L["Leave for the<br/>best open branch"]
  C -- no --> D
  B -- no --> D{"Nothing gained<br/>for 16 steps?"}
  D -- yes --> L
  D -- no --> A
  classDef leave fill:#F5B841,stroke:#B57F12,color:#1b1406
  class L leave
```

The first two checks are the MVT rule. The third is the guard, for targets that give nothing until the
attempt that works, such as a login. Together they form **GuardedMVT**, the policy this paper
introduces.

## Results

**The rule wins once the network is uneven.** Against a timeout re-tuned at every level,
MVT goes from 16% slower on uniform networks to 12% faster on uneven ones, crossing over near σ ≈ 0.5.

<p align="center">
  <img src="docs/speedup.png" alt="Speedup over the tuned fixed timeout against branch-value spread, on the abstract testbed and the agent harness. MVT and GuardedMVT rise from negative to positive as spread grows." width="88%">
</p>

**One setting handles both kinds of target.** Steps to reach the goal on the agent harness at σ = 1.2
(lower is better):

| Policy, one configuration | Diminishing returns | Constant hazard |
|---|:--:|:--:|
| Timeout tuned for constant hazard | 136.9 | **47.4** |
| Timeout tuned for diminishing returns | 95.1 | 135.1 |
| Best single timeout for both | 130.0 | 54.5 |
| Plain MVT | 89.9 | never finishes |
| **GuardedMVT** | **85.8** | 74.2 |

**It holds beyond the simulator.**

- **LLM agents:** with five local models choosing the actions, GuardedMVT solves every episode.
- **Containerised range:** on 12 HTTP services, it stays within 2.5% of a timeout tuned for that range.
- **Prompt injection:** across 20,652 actions under injected instructions, none left the allowed menu.
- **Scale:** the GPU simulator runs about 150,000 episodes a second on an Apple M4, 130× the
  sequential engine.

**Where it does not help.** A tuned timeout still wins on uniform networks, on the NASim simulator, and
when every target is known to be constant-hazard. The services are mock or purpose-built fixtures, and
the LLM agents pick from a four-action menu. The paper discusses these limits in full.

## Quick start

```bash
git clone https://github.com/Hitme02/Forager.git && cd Forager
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                              # test suite
python -m ffs.realism.demo_llm --backend scripted      # watch four agents forage a mock network
sh demo/present.sh                                     # interactive talk on http://127.0.0.1:8780
```

The paper used Python 3.14. `mpi4py` needs a system MPI (for example `brew install open-mpi`), and the
interactive talk needs Node 18 or newer.

## Reproduce the paper

The data behind every table and figure is in [`results/`](results/), and these commands regenerate it:

| In the paper | Command |
|---|---|
| Tables 1 and 2, Fig. 1, sensitivity, learned thresholds | `python -m ffs.experiments.camera_ready all` |
| Ablations | `python -m ffs.experiments.ablations` |
| NASim | `python -m ffs.realism.run_nasim --seeds 12` |
| Table 3, LLM agents | `python -m ffs.realism.cr_llm_eval` ([full steps](results/README.md#llm-agents)) |
| Containerised range | Docker Compose ([full steps](results/README.md#containerised-range)) |
| Safety controls | `python -m ffs.realism.cr_safety` |
| GPU and MPI throughput | `python -m ffs.gpu.run_gpu --benchmark`, `mpirun -np 8 python -m ffs.mpi.worker_pool` |
| Render the tables and figure | `python -m ffs.experiments.tables_cr`, `python -m ffs.experiments.plot_cr` |

## Repository layout

```
ffs/              the Python package
  scheduler/      scheduling engine, policies (MVT, GuardedMVT, baselines), rate estimators
  simulator/      the controlled foraging model
  realism/        NASim, the sandboxed agent harness, LLM agents, safety tests
  experiments/    experiment drivers, statistics, tables and figures
  gpu/            batched GPU simulator
  mpi/            distributed worker pool
results/          per-seed data and statistics behind the paper
paper/            LaTeX source and PDF
docker/           isolated container range
demo/             the interactive conference talk
docs/             demo video and images
tests/            test suite
```

## Responsible use

This is a research instrument for authorised, defensive assessment. The agent harness refuses to act
unless it can prove it is sealed off from outside networks. Its agents can take only four actions:
probe, enumerate, try a planted default credential, and collect. It contains no exploits. See
[`ffs/realism/TIERB.md`](ffs/realism/TIERB.md) before running the live range.

## Citation

```bibtex
@inproceedings{forager2026,
  title     = {Knowing When to Walk Away: Foraging-Based Frontier Scheduling for
               Parallel Autonomous Penetration-Testing Agents},
  author    = {{Manas M. N.} and Pareek, Chhavi and Mehra, Hitarth and Patil, Chetan M.},
  booktitle = {Applications and Techniques in Information Security (ATIS 2026)},
  series    = {Communications in Computer and Information Science},
  publisher = {Springer},
  year      = {2026},
  note      = {To appear}
}
```
