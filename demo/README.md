# Interactive talks

Two animated talks share one deck and one server:

- **The ATIS 2026 presentation** at `/`: a walk through the paper, with a live playground that runs
  the real scheduler. [Watch the recording](../docs/forager-demo.mp4).
- **The PAGP (CS372IA) course talk** at `/pagp`: how the testing runs in parallel, on the GPU (PyTorch
  tensors and a hand-written Numba CUDA kernel) and across processes with MPI. It ends with a replay
  of one recorded attack as a dashboard, and the MPI manager-worker conversation.

## Run it

From the repository root, one command sets up what is missing, builds the deck, starts the server and
opens the browser (needs Python 3 and Node 18+):

```sh
./run.sh          # the course talk, http://127.0.0.1:8780/pagp
./run.sh atis     # the conference talk, http://127.0.0.1:8780/
```

The first run installs the Python packages into `.venv` and the deck's packages, which takes a few
minutes. The numbers on the course talk's GPU and MPI screens come from `demo/pagp_bench.py`
(`web/public/data/pagp.json`), measured on the laptop the talk was built on; re-run it to measure
yours: `.venv/bin/python demo/pagp_bench.py` (about 3 minutes, `--skip-mpi` without `mpirun`).

Press `F` for fullscreen and use the arrow keys. The light at the top right shows the mode:

- **Live**: the Python server is running, so the playground runs the real scheduler on 20 networks.
- **Recorded**: no server. The playground replays saved runs on 4 networks per setting.

| Key | Does |
|---|---|
| `→`, `Space` | next |
| `←` | back |
| `1` to `6` | jump to a chapter |
| `0` | landing screen |
| `F` | fullscreen |

## Words used on screen

| On screen | In the paper |
|---|---|
| Forager | GuardedMVT |
| the simple rule | plain MVT |
| time limit | fixed timeout |
| pays out slowly | diminishing value |
| locked until it opens | constant hazard |
| how uneven | heterogeneity σ |

## Where the numbers come from

`python demo/export.py` writes `web/public/data/` from `results/cr/`, the same files the paper's tables
use, and stops if a checked number differs from the paper. The GPU and MPI figures are copied from the
paper. The playground's runs are recorded tick by tick by `engine.py`.

## Develop

```sh
python demo/server.py                          # API on :8780
cd demo/web && npm run dev                     # Vite on :5174, proxies /api
node scripts/deck-shots.mjs <dir>              # screenshot every screen
node scripts/overflow-check.mjs                # flag text outside its box
node scripts/record.mjs ../../docs/forager-demo.mp4   # re-record the demo video (needs ffmpeg)
```
