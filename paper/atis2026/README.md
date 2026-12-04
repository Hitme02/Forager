# Paper

**Knowing When to Walk Away: Foraging-Based Frontier Scheduling for Parallel Autonomous
Penetration-Testing Agents.** Accepted at ATIS 2026, the 16th International Conference on
Applications and Techniques in Information Security (Springer CCIS). [Read the PDF](main.pdf).

## Build

```bash
cd paper/atis2026
pdflatex main && pdflatex main     # -> main.pdf
```

The bibliography is inline, so no BibTeX pass is needed. The folder also compiles on Overleaf.

## Generated content

The figure and the table bodies are generated from `results/cr/`:

```bash
python -m ffs.experiments.plot_cr     # -> figs/fig_speedup.pdf
python -m ffs.experiments.tables_cr   # -> tables/{sweep,robust,llm}.tex
```
