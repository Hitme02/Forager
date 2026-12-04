# Results

The data behind the ATIS 2026 paper. Everything is written by the drivers in `ffs/`; nothing is
typed by hand. Run the commands from the repository root.

| In the paper | Files | Driver |
|---|---|---|
| Table 1, Fig. 1a | `cr/abstract_*.csv`, `cr/crossover.csv` | `ffs.experiments.camera_ready abstract`, `crossover` |
| Table 2, Fig. 1b | `cr/tierb_*.csv`, `cr/robustness*.csv`, `cr/scale_*.csv` | `ffs.experiments.camera_ready tierb`, `scale` |
| Sensitivity, learned thresholds | `cr/sensitivity*.csv`, `cr/learn*` | `ffs.experiments.camera_ready sensitivity`, `learn` |
| Table 3 (LLM agents) | `cr/llm/` | `ffs.realism.cr_llm_eval` |
| Containerised range | `cr/live/` | `ffs.realism.run_live_eval` |
| Safety controls | `cr/safety_*` | `ffs.realism.cr_safety` |
| Ablations | `ablation_*.csv`, `ablations.png` | `ffs.experiments.ablations`, `plot_ablations` |
| NASim | `nasim_sweep.csv` | `ffs.realism.run_nasim` |

`*_perseed.csv` has one row per episode; `*_stats.csv` has the paired bootstrap intervals and
Holm-corrected tests.

NASim imports Tk: on Homebrew Python, run `brew install python-tk@3.14` first.

## LLM agents

Needs [Ollama](https://ollama.com) 0.20.3 with `qwen2.5:7b`, `qwen2.5:1.5b`, `llama3.1:8b`,
`gemma2:9b` and `mistral:7b`.

```bash
python -m ffs.realism.cr_llm_eval
python -m ffs.realism.cr_llm_eval --entry-mode productive --tag _prod --no-ablation --replay-episodes 0
```

Replies are memoised by prompt in `cr/llm/cache_*.json` (decoding is greedy, so a memoised reply
equals a fresh one). Delete a cache to query the model again.

## Containerised range

Needs Docker. The range has no route to the internet, and the harness refuses to run if it finds one.

```bash
python docker/eval/make_eval_range.py                       # writes compose.yml and manifest.json
cd docker/eval && docker compose -p ffs_eval -f compose.yml build
docker compose -p ffs_eval -f compose.yml up -d $(seq -f "svc%g" 0 11) ollama
for t in 80 90; do docker compose -p ffs_eval -f compose.yml run --rm --no-deps \
  -e LIVE_WORKERS=2 -e LIVE_TARGET=0.$t -e LIVE_OUT=/out/t$t harness; done
docker compose -p ffs_eval -f compose.yml down
```
