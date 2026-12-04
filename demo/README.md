# Interactive talk

The ATIS 2026 presentation: an animated walk through the paper, with a live playground that runs the
real scheduler. [Watch the recording](../docs/forager-demo.mp4).

## Run it

```sh
sh demo/present.sh        # builds once (needs Node 18+), then serves http://127.0.0.1:8780
```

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
