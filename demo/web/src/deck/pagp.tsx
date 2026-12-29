// The PAGP course talk: how the simulation runs in parallel. Every number on these screens comes
// from demo/pagp_bench.py, measured on the laptop the talk runs on.
// Colour here: amber = the GPU, blue = the same tensor code on the CPU, grey = plain Python one
// run at a time, green = useful work, coral = time wasted waiting.
import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useMemo, useRef, useState } from 'react'
import { fetchTrace, useLoad } from '../lib/api'
import { derive, type Derived } from '../lib/trace'
import type { Regime, Trace } from '../lib/types'
import { Box, gridLayout, Robot, useLoop } from './net'
import { Big, Chips, Frame, Reveal, drawIn, pct, toPath, type ScreenProps } from './ui'
import { Guard, Locked } from './screens/catch'
import { Bee, Rule } from './screens/idea'
import { Play } from './screens/play'
import { Team, Timeout } from './screens/problem'
import { End } from './screens/reality'
import { Both } from './screens/results'
import { Title } from './screens/title'
import type { Talk } from './talks'

interface BatchPoint { batch: number; eps: number; slowest: number; steps: number }
interface Pagp {
  measured: string
  machine: { chip: string; cores: number; p_cores: number; e_cores: number; torch: string; torch_threads: number }
  gpu_device: string
  python_eps: number
  gpu_curve: BatchPoint[]
  cpu_curve: BatchPoint[]
  sweep: { episodes: number; seconds: number; per_level: number; configs: number; points: { sigma: number; pct: number; timeout: number }[] }
  cuda: { mode: string; episodes: number; points: { sigma: number; cuda_pct: number; torch_pct: number }[] }
  mpi: { episodes: number; repeats: number; rows: { ranks: number; workers: number; eps: number; speedup: number }[] } | null
  paper: { gpu_eps: number; gpu_speedup: number; mpi_speedup: number; mpi_workers: number }
}

let pagpP: Promise<Pagp> | null = null
const fetchPagp = () => (pagpP ??= fetch('/data/pagp.json').then((r) => {
  if (!r.ok) throw new Error('missing data/pagp.json: run demo/pagp_bench.py')
  return r.json() as Promise<Pagp>
}))
const usePagp = () => useLoad(fetchPagp, [])

const fmt = (n: number) => Math.round(n).toLocaleString('en-US')
const kfmt = (n: number) => (n >= 1048576 ? `${n / 1048576}M` : n >= 1024 ? `${n / 1024}K` : `${n}`)
const best = (c: BatchPoint[]) => c.reduce((a, b) => (b.eps > a.eps ? b : a), c[0])

/** Derived figures several screens and the close share. */
function figures(p: Pagp) {
  const gpu = best(p.gpu_curve)
  const cpu = best(p.cpu_curve)
  const big = p.gpu_curve[p.gpu_curve.length - 1]
  const seven = p.mpi?.rows.find((r) => r.workers === 7)
  return {
    gpu, cpu, big,
    gpuX: gpu.eps / p.python_eps,
    cpuX: cpu.eps / p.python_eps,
    gpuOverCpu: gpu.eps / cpu.eps,
    bigSlowdown: gpu.eps / big.eps,
    pythonMinutes: p.sweep.episodes / p.python_eps / 60,
    mpi7: seven?.speedup ?? 0,
  }
}

/** Counts 0..max-1 every `period` ms while `on`, then wraps. */
function useTicker(on: boolean, period: number, max: number) {
  const [k, setK] = useState(0)
  useEffect(() => {
    setK(0)
    if (!on) return
    const id = window.setInterval(() => setK((x) => (x + 1) % max), period)
    return () => clearInterval(id)
  }, [on, period, max])
  return k
}

// ---- every run is one lane ------------------------------------------------------------------
const ROWS = 11
const COLS = 22
const leaving = (r: number, c: number) => (r * 7 + c * 5) % 19 === 0

const THUMB = gridLayout(40, 10, 25, 8, 19)
const THUMB_AGENTS = [3, 7, 12, 18, 21, 26, 33, 38]
const THUMB_LEVEL = Array.from({ length: 40 }, (_, i) => [0.9, 0.2, 0.5, 0.05, 0.7, 0.3, 1, 0.15][(i * 5) % 8])

/** One run, as on the earlier screens: a team of 8 agents on 40 services. */
function OneRun() {
  return (
    <div>
      <svg width={THUMB.width} height={THUMB.height} viewBox={`0 -6 ${THUMB.width} ${THUMB.height + 6}`} aria-hidden style={{ overflow: 'visible' }}>
        {THUMB.pts.map((q, i) => <Box key={i} x={q.x} y={q.y} s={THUMB.s} level={THUMB_LEVEL[i]} />)}
        {THUMB_AGENTS.map((i) => <Robot key={i} x={THUMB.pts[i].x + THUMB.s / 2} y={THUMB.pts[i].y - 1} s={0.42} color="var(--ink)" />)}
      </svg>
      <p className="f-note" style={{ marginTop: 10 }}>Each run: 8 agents on 40 services, until the job is done.</p>
    </div>
  )
}

export function Lanes({ build }: ScreenProps) {
  const { data: p } = usePagp()
  const col = useTicker(build >= 1, 190, COLS + 6)
  const heads = ['Testing it needs hundreds of thousands of runs.', 'On the GPU, each run is one lane.', 'If-statements become masks.']
  const sups = [
    'No run depends on another, so all of them can run at the same time.',
    'Each step updates every run at once, with a few tensor operations.',
    'Every lane computes both outcomes, and a mask keeps the right one.',
  ]
  const CW = 30
  const CH = 22
  const LX = 120
  const W = LX + COLS * (CW + 6)
  const H = ROWS * (CH + 10) + 30
  const lane = p?.sweep.per_level ?? 16384
  return (
    <Frame head={heads[build]} support={sups[build]}>
      <div className="row" style={{ alignItems: 'flex-start', gap: 56 }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden style={{ overflow: 'visible' }}>
          <text className="tick-l" x={LX} y={10}>step →</text>
          {Array.from({ length: ROWS }, (_, r) => {
            const y = 26 + r * (CH + 10)
            const label = r === ROWS - 1 ? `run ${fmt(lane)}` : r === ROWS - 2 ? '⋮' : `run ${r + 1}`
            return (
              <motion.g key={r} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: build === 0 ? r * 0.08 : 0 }}>
                <text className="tick-l" x={LX - 16} y={y + CH - 5} textAnchor="end">{label}</text>
                {r !== ROWS - 2 && Array.from({ length: COLS }, (_, c) => {
                  const done = build >= 1 && c < col
                  const now = build >= 1 && c === col
                  const masked = build >= 2 && (done || now) && leaving(r, c)
                  return (
                    <rect key={c} x={LX + c * (CW + 6)} y={y} width={CW} height={CH} rx={5}
                      fill={masked ? 'none' : now ? 'var(--forager)' : done ? 'var(--nectar)' : 'var(--panel)'}
                      fillOpacity={done && !masked ? 0.6 : 1}
                      stroke={masked ? 'var(--forager)' : 'var(--line)'} strokeWidth={masked ? 2.5 : 1} />
                  )
                })}
              </motion.g>
            )
          })}
        </svg>
        <div style={{ width: 360, paddingTop: 20, position: 'relative' }}>
          <Reveal on={build === 0} style={{ position: 'absolute' }}>
            {p && <Big tone="forager" label="runs in one sweep of the simulator">{fmt(p.sweep.episodes)}</Big>}
            <div style={{ marginTop: 30 }}><OneRun /></div>
          </Reveal>
          <Reveal on={build === 1} style={{ position: 'absolute' }}>
            <div className="card" style={{ width: 340 }}>
              <div className="k">One tensor</div>
              <p className="mono" style={{ fontSize: 26, color: 'var(--ink)', marginTop: 12 }}>{fmt(lane)} × 8</p>
              <p>runs × agents. Every step is one pass over all of it.</p>
            </div>
          </Reveal>
          <Reveal on={build === 2} style={{ position: 'absolute' }}>
            <div className="card" style={{ width: 360 }}>
              <div className="k">The real line</div>
              <p className="mono" style={{ fontSize: 17, color: 'var(--ink)', marginTop: 12, lineHeight: 1.5 }}>
                state = torch.where(<br />&nbsp;&nbsp;abandon,<br />&nbsp;&nbsp;torch.ones_like(state),<br />&nbsp;&nbsp;state)
              </p>
              <div className="row" style={{ gap: 18, marginTop: 18, fontSize: 17, color: 'var(--ink-2)' }}>
                <span className="row" style={{ gap: 8 }}><i style={{ width: 16, height: 16, borderRadius: 4, background: 'var(--nectar)', opacity: 0.6 }} />working</span>
                <span className="row" style={{ gap: 8 }}><i style={{ width: 16, height: 16, borderRadius: 4, border: '2.5px solid var(--forager)' }} />leaving</span>
              </div>
            </div>
          </Reveal>
        </div>
      </div>
    </Frame>
  )
}

// ---- throughput against batch size ----------------------------------------------------------
export function Batch({ build }: ScreenProps) {
  const { data: p } = usePagp()
  const W = 900
  const H = 430
  const PL = 84
  const PB = 52
  const x = (b: number) => PL + ((Math.log2(b) - 6) / 14) * (W - PL - 30)
  const y = (e: number) => 14 + ((5.5 - Math.log10(e)) / 3) * (H - 14 - PB)
  const line = (c: BatchPoint[]) => c.map((q) => `${x(q.batch).toFixed(1)},${y(q.eps).toFixed(1)}`).join(' ')
  const f = p ? figures(p) : null
  return (
    <Frame head={build === 0 ? 'Big batches keep the GPU busy.' : 'Most of the speed comes from the rewrite.'}
      support={build === 0 ? 'With small batches, the time goes on launching work, not doing it.'
        : `The same tensor code on the CPU is already ${f ? Math.round(f.cpuX) : '…'}× faster than Python.`}>
      {p && f && (
        <div className="row" style={{ alignItems: 'flex-start', gap: 50 }}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden style={{ overflow: 'visible' }}>
            {([[1e3, '1k/s'], [1e4, '10k/s'], [1e5, '100k/s']] as const).map(([v, l]) => (
              <g key={v}>
                <line className="grid" x1={PL} x2={W - 30} y1={y(v)} y2={y(v)} />
                <text className="tick-l" x={PL - 12} y={y(v) + 5} textAnchor="end">{l}</text>
              </g>
            ))}
            {[64, 1024, 16384, 262144, 1048576].map((b) => (
              <text key={b} className="tick-l" x={x(b)} y={H - PB + 26} textAnchor="middle">{kfmt(b)}</text>
            ))}
            <text className="ax-l" x={W - 30} y={H - 2} textAnchor="end">runs per batch →</text>
            <line x1={PL} x2={W - 30} y1={y(p.python_eps)} y2={y(p.python_eps)} stroke="var(--ink-3)" strokeWidth={2.5} strokeDasharray="8 7" />
            <text className="ax-l" x={W - 30} y={y(p.python_eps) - 12} textAnchor="end" style={{ fill: 'var(--ink-3)' }}>Python, one run at a time</text>
            <motion.path d={toPath(line(p.gpu_curve))} fill="none" stroke="var(--forager)" strokeWidth={4.5} {...drawIn(1.3)} />
            {p.gpu_curve.map((q, i) => <motion.circle key={q.batch} cx={x(q.batch)} cy={y(q.eps)} r={6.5} fill="var(--forager)" initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: 0.2 + i * 0.12 }} />)}
            <text x={x(f.gpu.batch) - 14} y={y(f.gpu.eps) - 18} textAnchor="end" className="ax-l" style={{ fill: 'var(--forager)', fontWeight: 700 }}>GPU</text>
            {build >= 1 && (
              <g>
                <motion.path d={toPath(line(p.cpu_curve))} fill="none" stroke="var(--timeout)" strokeWidth={4} {...drawIn(1.1)} />
                {p.cpu_curve.map((q) => <circle key={q.batch} cx={x(q.batch)} cy={y(q.eps)} r={5.5} fill="var(--timeout)" />)}
                <motion.text x={x(65536)} y={y(f.cpu.eps) + 34} textAnchor="middle" className="ax-l" style={{ fill: 'var(--timeout)', fontWeight: 700 }}
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.8 }}>CPU, same tensor code</motion.text>
              </g>
            )}
          </svg>
          <div style={{ width: 330, paddingTop: 10, position: 'relative' }}>
            <Reveal on={build === 0} style={{ position: 'absolute' }}>
              <Big tone="forager" label={`GPU against plain Python, at ${kfmt(f.gpu.batch)} runs per batch`}>{Math.round(f.gpuX)}×</Big>
            </Reveal>
            <Reveal on={build === 1} style={{ position: 'absolute' }}>
              <Big tone="forager" label="what the GPU adds over the same code on the CPU">{f.gpuOverCpu.toFixed(1)}×</Big>
            </Reveal>
            <p className="f-note" style={{ position: 'absolute', top: 250, width: 320 }}>Measured on this laptop ({p.machine.chip}), best of 3 runs.</p>
          </div>
        </div>
      )}
    </Frame>
  )
}

// ---- lockstep: the batch waits for its slowest run ------------------------------------------
const FINISH = [78, 92, 64, 101, 88, 0, 70, 95, 83, 110]

export function Lockstep(_: ScreenProps) {
  const { data: p } = usePagp()
  const f = p ? figures(p) : null
  const slowest = f?.big.slowest ?? 137
  const end = f?.big.steps ?? 256
  const fin = FINISH.map((v) => v || slowest)
  const k = useTicker(!!p, 28, 175)
  const t = Math.min(end, k * 2)
  const W = 880
  const LX = 20
  const sx = (s: number) => LX + (s / end) * (W - LX - 20)
  const LH = 24
  const top = 46
  return (
    <Frame head="The whole batch waits for its slowest run." support="Checking for the end stalls the GPU, so it only checks every 128 steps.">
      <div className="row" style={{ alignItems: 'flex-start', gap: 50 }}>
        <svg width={W} height={top + fin.length * (LH + 12) + 40} aria-hidden style={{ overflow: 'visible' }}>
          {[128, end].map((s) => (
            <g key={s}>
              <line x1={sx(s)} x2={sx(s)} y1={top - 14} y2={top + fin.length * (LH + 12)} stroke="var(--ink-3)" strokeWidth={2} strokeDasharray="6 6" />
              <text className="tick-l" x={sx(s)} y={top - 24} textAnchor="middle">check at step {s}</text>
            </g>
          ))}
          {fin.map((v, i) => {
            const y = top + i * (LH + 12)
            const slow = v === slowest
            return (
              <g key={i}>
                <rect x={LX} y={y} width={sx(end) - LX} height={LH} rx={6} fill="var(--panel)" />
                <rect x={LX} y={y} width={sx(Math.min(t, v)) - LX} height={LH} rx={6} fill="var(--nectar)" fillOpacity={0.75} />
                {t > v && <rect x={sx(v)} y={y} width={sx(t) - sx(v)} height={LH} fill="var(--stuck)" fillOpacity={0.28} />}
                {slow && t >= 128 && <text x={sx(v) + 10} y={y + LH - 6} style={{ fill: 'var(--ink)', fontSize: 16, fontWeight: 700 }}>slowest run: {v} steps</text>}
              </g>
            )
          })}
          <g transform={`translate(0 ${top + fin.length * (LH + 12) + 26})`} style={{ fontSize: 17 }}>
            <rect x={LX} y={-13} width={16} height={16} rx={4} fill="var(--nectar)" fillOpacity={0.75} />
            <text x={LX + 24} y={1} style={{ fill: 'var(--ink-2)' }}>working</text>
            <rect x={LX + 130} y={-13} width={16} height={16} rx={4} fill="var(--stuck)" fillOpacity={0.4} />
            <text x={LX + 154} y={1} style={{ fill: 'var(--ink-2)' }}>finished, still in the batch</text>
          </g>
        </svg>
        <div style={{ width: 330, paddingTop: 30 }}>
          {f && <Big tone="stuck" label={`slower with ${kfmt(f.big.batch)} runs: the batch ran ${f.big.steps} steps, not 128`}>{f.bigSlowdown.toFixed(1)}×</Big>}
        </div>
      </div>
    </Frame>
  )
}

// ---- the hand-written CUDA kernel -----------------------------------------------------------
function Mapping({ kind }: { kind: 'torch' | 'cuda' }) {
  const W = 470
  if (kind === 'torch') {
    return (
      <svg width={W} height={150} aria-hidden style={{ overflow: 'visible' }}>
        {Array.from({ length: 34 }, (_, i) => (
          <motion.rect key={i} x={i * 13.8} y={30} width={9} height={46} rx={2} fill="var(--forager)"
            initial={{ opacity: 0 }} animate={{ opacity: 0.85 }} transition={{ delay: i * 0.03 }} />
        ))}
        <text className="tick-l" x={0} y={18}>launch, launch, launch … dozens every step</text>
        <text className="tick-l" x={0} y={106}>all runs move together, step by step</text>
        <text className="tick-l" x={W} y={140} textAnchor="end">time →</text>
      </svg>
    )
  }
  const lens = [0.62, 0.8, 0.55, 0.92, 0.7, 0.74, 0.58, 0.86]
  return (
    <svg width={W} height={150} aria-hidden style={{ overflow: 'visible' }}>
      <rect x={0} y={4} width={W} height={18} rx={4} fill="var(--forager)" fillOpacity={0.85} />
      <text x={10} y={18} style={{ fill: '#1a1306', fontSize: 14, fontWeight: 700 }}>one launch</text>
      {lens.map((l, i) => (
        <g key={i}>
          <motion.rect x={0} y={32 + i * 11} height={7} rx={3} fill="var(--nectar)" initial={{ width: 0 }} animate={{ width: l * W }} transition={{ duration: 1.2, delay: 0.2 }} />
          {l < 0.92 && <rect x={l * W} y={32 + i * 11} width={(0.92 - l) * W} height={7} fill="var(--stuck)" fillOpacity={0.28} />}
        </g>
      ))}
      <text className="tick-l" x={0} y={140}>a warp of 32 threads waits for its slowest</text>
    </svg>
  )
}

export function Cuda({ build }: ScreenProps) {
  const { data: p } = usePagp()
  const c = p?.cuda
  const sim = c?.mode !== 'nvidia'
  return (
    <Frame head={build === 0 ? 'We also wrote the GPU code by hand.' : 'Both versions find the same pattern.'}
      support={build === 0 ? 'A Numba CUDA kernel: one thread runs one whole episode, then stops.'
        : sim ? 'Checked in Numba’s CUDA simulator, since this laptop has no NVIDIA GPU.' : 'Run on this machine’s NVIDIA GPU.'}>
      <AnimatePresence mode="wait">
        {build === 0 ? (
          <motion.div key="maps" className="cards" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="card" style={{ width: 550 }}>
              <div className="k">PyTorch tensors</div>
              <h3 style={{ marginTop: 6 }}>One lane per run</h3>
              <div style={{ marginTop: 22 }}><Mapping kind="torch" /></div>
            </div>
            <div className="card on" style={{ width: 550 }}>
              <div className="k">Numba CUDA kernel</div>
              <h3 style={{ marginTop: 6 }}>One thread per run</h3>
              <div style={{ marginTop: 22 }}><Mapping kind="cuda" /></div>
            </div>
          </motion.div>
        ) : (
          <motion.div key="check" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div style={{ display: 'grid', gridTemplateColumns: '300px 300px 300px', rowGap: 26, alignItems: 'baseline' }}>
              <span />
              <span style={{ fontSize: 20, color: 'var(--forager)', fontWeight: 700 }}>CUDA kernel</span>
              <span style={{ fontSize: 20, color: 'var(--ink-2)' }}>Tensor version</span>
              {c?.points.map((q) => [
                <span key={`${q.sigma}l`} style={{ fontSize: 26 }}>{q.sigma === 0 ? 'Even network' : 'Very uneven network'}</span>,
                <span key={`${q.sigma}a`} className="mono" style={{ fontSize: 40, color: 'var(--forager)' }}>{pct(q.cuda_pct, 1)}</span>,
                <span key={`${q.sigma}b`} className="mono" style={{ fontSize: 40, color: 'var(--ink-2)' }}>{pct(q.torch_pct, 1)}</span>,
              ])}
            </div>
            <p className="f-note" style={{ marginTop: 40, maxWidth: 900 }}>
              The simple rule against a 20-step time limit; positive means the rule is faster. The kernel ran {c?.episodes} episodes
              in the simulator, the tensor version 8,192, so small gaps are noise. On an NVIDIA GPU, such as Colab’s free T4, it runs for real.
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </Frame>
  )
}

// ---- what the GPU found ---------------------------------------------------------------------
export function GpuSweep(_: ScreenProps) {
  const { data: p } = usePagp()
  const f = p ? figures(p) : null
  const W = 860
  const H = 400
  const PL = 70
  const lo = -30
  const hi = 20
  const x = (s: number) => PL + (s / 1.2) * (W - PL - 40)
  const y = (v: number) => 20 + ((hi - v) / (hi - lo)) * (H - 70)
  const pts = p?.sweep.points ?? []
  const line = pts.map((q) => `${x(q.sigma).toFixed(1)},${y(q.pct).toFixed(1)}`).join(' ')
  return (
    <Frame head={`A whole sweep in ${p ? Math.round(p.sweep.seconds) : '…'} seconds.`}
      support={p && f ? `${fmt(p.sweep.episodes)} runs on the laptop GPU. One at a time in Python: about ${Math.round(f.pythonMinutes)} minutes.` : ''}>
      {p && (
        <div className="row" style={{ alignItems: 'flex-start', gap: 60 }}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden style={{ overflow: 'visible' }}>
            {[-20, -10, 10].map((v) => (
              <g key={v}><line className="grid" x1={PL} x2={W - 40} y1={y(v)} y2={y(v)} /><text className="tick-l" x={PL - 12} y={y(v) + 5} textAnchor="end">{v > 0 ? '+' : ''}{v}%</text></g>
            ))}
            <line className="zero" x1={PL} x2={W - 40} y1={y(0)} y2={y(0)} />
            <text x={PL + 8} y={y(0) - 12} className="ax-l" style={{ fill: 'var(--timeout)' }}>best time limit, tuned at every level</text>
            <text className="ax-l" x={x(0)} y={H - 14} textAnchor="middle">even</text>
            <text className="ax-l" x={x(1.2)} y={H - 14} textAnchor="middle">very uneven</text>
            <text x={W - 40} y={y(hi) + 4} textAnchor="end" className="tick-l">faster ↑</text>
            {pts.length > 1 && <motion.path d={toPath(line)} fill="none" stroke="var(--plain)" strokeWidth={5} {...drawIn(1.3, 0.2)} />}
            {pts.map((q, i) => <motion.circle key={q.sigma} cx={x(q.sigma)} cy={y(q.pct)} r={7} fill="var(--plain)" initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: 0.3 + i * 0.22 }} />)}
            {pts.length > 0 && <text x={x(1.2) - 14} y={y(pts[pts.length - 1].pct) - 18} textAnchor="end" className="ax-l" style={{ fill: 'var(--plain)', fontWeight: 700 }}>Simple rule</text>}
          </svg>
          <div style={{ width: 340, paddingTop: 20 }}>
            <Big tone="forager" label={`for ${p.sweep.configs} settings × ${fmt(p.sweep.per_level)} runs, tuning included`}>{p.sweep.seconds.toFixed(1)} s</Big>
            <p className="f-note" style={{ marginTop: 34 }}>The same pattern as the paper: the time limit wins on even networks, the rule on uneven ones.</p>
          </div>
        </div>
      )}
    </Frame>
  )
}

// ---- MPI: idle workers pull the next chunk --------------------------------------------------
const WORKERS = 7
const SPEED = [1, 0.95, 1.05, 0.42, 0.4, 0.45, 0.38]

function Pool({ pCores }: { pCores: number }) {
  const [prog, setProg] = useState<number[]>(() => SPEED.map((_, i) => (i * 0.37) % 1))
  const [done, setDone] = useState<number[]>(() => SPEED.map(() => 0))
  const jitter = useRef(SPEED.map(() => 1))
  useEffect(() => {
    const id = window.setInterval(() => {
      setProg((ps) => {
        const next = [...ps]
        const fin: number[] = []
        for (let i = 0; i < WORKERS; i++) {
          next[i] += 0.045 * SPEED[i] * jitter.current[i]
          if (next[i] >= 1) { next[i] = 0; fin.push(i); jitter.current[i] = 0.7 + Math.random() * 0.6 }
        }
        if (fin.length) setDone((d) => d.map((v, i) => (fin.includes(i) ? v + 1 : v)))
        return next
      })
    }, 60)
    return () => clearInterval(id)
  }, [])
  const RW = 44
  const MX = 150
  const MY = 4 + (WORKERS * RW) / 2
  const BX = 520
  return (
    <svg width={1180} height={WORKERS * RW + 40} aria-hidden style={{ overflow: 'visible' }}>
      <rect x={0} y={MY - 70} width={MX} height={140} rx={18} fill="var(--panel)" stroke="var(--forager)" strokeWidth={2.5} />
      <text x={MX / 2} y={MY - 30} textAnchor="middle" style={{ fill: 'var(--forager)', fontWeight: 700, fontSize: 20 }}>manager</text>
      <text x={MX / 2} y={MY - 6} textAnchor="middle" className="tick-l">rank 0</text>
      {Array.from({ length: 6 }, (_, i) => <rect key={i} x={28 + i * 16} y={MY + 18} width={12} height={26} rx={3} fill="var(--nectar)" fillOpacity={0.7} />)}
      <text x={MX / 2} y={MY + 98} textAnchor="middle" className="tick-l">chunks of runs</text>
      {Array.from({ length: WORKERS }, (_, i) => {
        const y = 10 + i * RW
        return (
          <g key={i}>
            <line x1={MX} y1={MY} x2={BX - 120} y2={y + 14} stroke="var(--line)" strokeWidth={1.5} />
            <motion.circle key={done[i]} r={7} fill="var(--forager)" initial={{ cx: MX, cy: MY, opacity: done[i] ? 1 : 0 }}
              animate={{ cx: BX - 120, cy: y + 14, opacity: 0 }} transition={{ duration: 0.5, ease: 'easeOut' }} />
            <text x={BX - 104} y={y + 20} className="tick-l">rank {i + 1}</text>
            <rect x={BX - 40} y={y + 3} width={30} height={22} rx={5} fill="none"
              stroke={i + 1 < pCores ? 'var(--forager)' : 'var(--ink-3)'} strokeWidth={1.5} />
            <text x={BX - 25} y={y + 19} textAnchor="middle" style={{ fontFamily: 'var(--mono)', fontSize: 13, fontWeight: 700, fill: i + 1 < pCores ? 'var(--forager)' : 'var(--ink-3)' }}>
              {i + 1 < pCores ? 'P' : 'E'}
            </text>
            <rect x={BX} y={y + 2} width={420} height={24} rx={6} fill="var(--panel)" />
            <rect x={BX} y={y + 2} width={420 * prog[i]} height={24} rx={6} fill="var(--nectar)" fillOpacity={0.75} />
            <text x={BX + 440} y={y + 20} className="tick-l">{done[i]} done</text>
          </g>
        )
      })}
    </svg>
  )
}

export function Mpi({ build }: ScreenProps) {
  const { data: p } = usePagp()
  const f = p ? figures(p) : null
  const rows = (p?.mpi?.rows ?? []).filter((r) => r.ranks >= 2)
  const W = 760
  const H = 420
  const PL = 60
  const PB = 54
  const maxW = Math.max(9, ...rows.map((r) => r.workers))
  const x = (w: number) => PL + ((w - 1) / (maxW - 1)) * (W - PL - 30)
  const y = (s: number) => 14 + ((maxW - s) / maxW) * (H - 14 - PB)
  const line = rows.map((r) => `${x(r.workers).toFixed(1)},${y(r.speedup).toFixed(1)}`).join(' ')
  const pc = p?.machine.p_cores ?? 4
  return (
    <Frame head={build === 0 ? 'The full scheduler runs in separate processes.' : `${WORKERS} workers: ${f ? f.mpi7.toFixed(1) : '…'}× faster.`}
      support={build === 0 ? 'Idle workers ask the manager for the next chunk, so uneven runs balance out.'
        : `Past ${pc - 1} workers, runs land on the ${p?.machine.chip ?? 'chip'}’s slower efficiency cores.`}>
      <AnimatePresence mode="wait">
        {build === 0 ? (
          <motion.div key="pool" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <Pool pCores={p?.machine.p_cores ?? 4} />
            <div className="row" style={{ gap: 30, marginTop: 8 }}>
              <p className="f-note">MPI send and receive between processes, with no shared memory.</p>
              <p className="f-note"><b className="forager-ink">P</b>: a fast performance core. <b style={{ color: 'var(--ink-2)' }}>E</b>: a slower efficiency core.</p>
            </div>
          </motion.div>
        ) : (
          <motion.div key="scale" className="row" style={{ alignItems: 'flex-start', gap: 60 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} aria-hidden style={{ overflow: 'visible' }}>
              <rect x={x(pc - 0.5)} y={14} width={x(maxW) + 10 - x(pc - 0.5)} height={H - 14 - PB} fill="var(--panel)" />
              <text x={x(pc - 0.5) + 12} y={40} className="ax-l" style={{ fill: 'var(--ink-3)' }}>efficiency cores</text>
              {[2, 4, 6, 8].map((v) => (
                <g key={v}><line className="grid" x1={PL} x2={W - 30} y1={y(v)} y2={y(v)} /><text className="tick-l" x={PL - 12} y={y(v) + 5} textAnchor="end">{v}×</text></g>
              ))}
              {Array.from({ length: maxW }, (_, i) => i + 1).map((w) => <text key={w} className="tick-l" x={x(w)} y={H - PB + 26} textAnchor="middle">{w}</text>)}
              <text className="ax-l" x={W - 30} y={H - 2} textAnchor="end">worker processes →</text>
              <line x1={x(1)} y1={y(1)} x2={x(maxW)} y2={y(maxW)} stroke="var(--ink-3)" strokeWidth={2} strokeDasharray="7 7" />
              <text x={x(maxW - 1.6)} y={y(maxW - 0.6)} className="ax-l" style={{ fill: 'var(--ink-3)' }} textAnchor="end">ideal</text>
              {rows.length > 1 && <motion.path d={toPath(line)} fill="none" stroke="var(--forager)" strokeWidth={4.5} {...drawIn(1.2)} />}
              {rows.map((r, i) => <motion.circle key={r.ranks} cx={x(r.workers)} cy={y(r.speedup)} r={7} fill="var(--forager)" initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: 0.2 + i * 0.15 }} />)}
            </svg>
            <div style={{ width: 330, paddingTop: 30 }}>
              {f && <Big tone="forager" label={`with ${WORKERS} worker processes, against one process`}>{f.mpi7.toFixed(1)}×</Big>}
              <p className="f-note" style={{ marginTop: 30 }}>Measured on this laptop, median of {p?.mpi?.repeats} runs of {fmt(p?.mpi?.episodes ?? 0)} episodes.</p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </Frame>
  )
}

// ---- putting it together: one recorded attack as a dashboard, then how thousands are run --------
// The replay is a recorded trace (demo/engine.py: the production scheduler on the mock range).
// The mock range's services have only numbers, so they are labelled S01 to S40. The MPI pool runs
// the same scheduler on the simulated network and the GPU a simpler model; the two share nothing.
const RSEED = 2       // recorded seed: 61 steps, all 16 moves are exit 2
const RFPS = 2        // replay steps per second, steady
const LEAD = 0.6      // seconds before the first step moves
const TAIL = 1.5      // seconds the last step stays before the replay counts as ended
const FRESH = 4       // steps an agent's row keeps saying what Forager just did with it
const CHUNK = 25      // worker_pool.py --chunk default
const BUDGET = 16     // GuardedMVT budget_cap: leave after this many steps with nothing

type Kind = 'in' | 'empty' | 'locked' | 'slow' | 'goal'
interface Ev { f: number; w: number; s: number; kind: Kind }

const svc = (s: number) => `S${String(s + 1).padStart(2, '0')}`

/** What happens in the replay, step by step: agents getting in, and leaving with the exit that fired. */
function events(t: Trace, d: Derived): Ev[] {
  const { W, S, n, cell, collected } = d
  const at = (k: number, s: number) => (k < 0 ? 0 : collected[k * S + s])
  const out: Ev[] = []
  for (let f = 1; f < n; f++) {
    for (const s of t.frames[f].o) {
      const w = Array.from({ length: W }, (_, i) => i).find((i) => cell[f * W + i] === s) ?? -1
      out.push({ f, w, s, kind: 'in' })
    }
    for (let w = 0; w < W; w++) {
      const s = cell[(f - 1) * W + w]
      if (cell[f * W + w] !== -1 || s === -1) continue
      let a = f - 1
      while (a > 0 && cell[(a - 1) * W + w] === s) a--
      let dry = 0
      for (let k = f - 1; k > a && at(k, s) - at(k - 1, s) <= 1e-9; k--) dry++
      out.push({ f, w, s, kind: dry < BUDGET ? 'slow' : at(f - 1, s) - at(a - 1, s) > 1e-9 ? 'empty' : 'locked' })
    }
    if (t.result.solved && f === t.result.ticks) out.push({ f, w: -1, s: -1, kind: 'goal' })
  }
  return out
}

/** Per agent and step: steps in a row with nothing on its current service, and value collected. */
function board(d: Derived) {
  const { n, W, S, cell, collected } = d
  const dry = new Int16Array(n * W)
  const got = new Float32Array(n * W)
  for (let w = 0; w < W; w++) {
    for (let f = 1; f < n; f++) {
      const i = f * W + w
      const s = cell[i]
      got[i] = got[i - W]
      if (s < 0 || cell[i - W] !== s) continue  // walking, or just arrived: the count starts again
      const g = collected[f * S + s] - collected[(f - 1) * S + s]
      if (g > 1e-9) got[i] += g
      dry[i] = g > 1e-9 ? 0 : dry[i - W] + 1
    }
  }
  return { dry, got }
}

/** Agent numbers as words: "Agent 3", "Agents 3 and 6", "Agents 3, 6 and 7". */
function agents(ws: number[]) {
  if (ws.some((w) => w < 0)) return ws.length > 1 ? 'Agents' : 'An agent'
  const ns = ws.map((w) => w + 1).sort((a, b) => a - b)
  return ns.length === 1 ? `Agent ${ns[0]}` : `Agents ${ns.slice(0, -1).join(', ')} and ${ns[ns.length - 1]}`
}

/** Plain words for one moment: one or more things of the same kind at the same step. */
function say(g: Ev[]) {
  const e = g[0]
  const who = agents(g.map((x) => x.w))
  const many = g.length > 1
  switch (e.kind) {
    case 'in': return { head: `${who} got in.`, line: 'A login worked, so there is something to collect.', tone: 'var(--nectar)' }
    case 'empty': return { head: `${who} ${many ? 'move' : 'moves'} on.`, line: `Emptied, then nothing for ${BUDGET} steps, so Forager moves on (Exit 2).`, tone: 'var(--forager)' }
    case 'locked': return { head: `${who} ${many ? 'give up on their services' : 'gives up on a service'}.`, line: `Still locked after ${BUDGET} steps, so Forager tries elsewhere (Exit 2).`, tone: 'var(--stuck)' }
    case 'slow': return { head: `${who} ${many ? 'move' : 'moves'} on.`, line: 'The service slowed below the team’s average (Exit 1).', tone: 'var(--forager)' }
    default: return { head: 'Done: half the value collected.', line: `It took ${e.f} steps, and no agent stayed stuck.`, tone: 'var(--nectar)' }
  }
}

/** What an agent's row says for a fresh decision. */
const TAG: Record<Kind, (s: string) => { text: string; tone: string }> = {
  in: () => ({ text: 'got in!', tone: 'var(--nectar)' }),
  empty: (s) => ({ text: `emptied ${s}, moving on`, tone: 'var(--forager)' }),
  locked: (s) => ({ text: `gave up on ${s}`, tone: 'var(--stuck)' }),
  slow: (s) => ({ text: `${s} slowed, moving on`, tone: 'var(--forager)' }),
  goal: () => ({ text: '', tone: '' }),
}

const clamp01 = (x: number) => Math.max(0, Math.min(1, x))

/** A clock that plays to `len` seconds and holds there; it can be paused, resumed and stopped. */
function usePlayer(len: number, ready: boolean) {
  const [t, setT] = useState(0)
  const [state, setState] = useState<'playing' | 'paused' | 'stopped'>('playing')
  const cur = useRef(0)
  useEffect(() => {
    if (!ready || state !== 'playing') return
    let raf = 0
    let prev = performance.now()
    const tick = (now: number) => {
      cur.current = Math.min(len, cur.current + Math.min(0.1, (now - prev) / 1000))
      prev = now
      setT(cur.current)
      if (cur.current >= len) return setState('paused')
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [ready, state, len])
  const reset = () => { cur.current = 0; setT(0) }
  return {
    t, state, ended: t >= len,
    play: () => { if (cur.current >= len) reset(); setState('playing') },
    pause: () => setState('paused'),
    stop: () => { reset(); setState('stopped') },
    seek: (sec: number) => { cur.current = Math.min(len, sec); setT(cur.current) },
  }
}

/** Many runs on the GPU: every lane takes the same step at the same time. */
function MiniLanes() {
  const t = useLoop(40)
  const col = Math.floor(t * 5) % 20
  return (
    <svg width={432} height={70} aria-hidden>
      {Array.from({ length: 4 * 16 }, (_, i) => {
        const c = i % 16
        return <rect key={i} x={c * 27} y={Math.floor(i / 16) * 18} width={22} height={12} rx={3}
          fill={c === col ? 'var(--forager)' : c < col ? 'var(--nectar)' : 'var(--panel-2)'} fillOpacity={c < col ? 0.6 : 1} />
      })}
    </svg>
  )
}

/** The MPI conversation between the manager and one worker, as a sequence diagram on a loop. */
function MpiChat() {
  const t = useLoop(12)
  const MX = 70
  const WX = 330
  const MSG = 1.4
  const msgs = [
    { right: false, y: 100, s: 0.3, say: 'I’m free', code: 'send(None, tag=REQUEST)' },
    { right: true, y: 158, s: 1.9, say: `a chunk of ${CHUNK} runs`, code: 'send(chunk, tag=TASK)' },
    { right: false, y: 374, s: 8.6, say: 'results, and I’m free', code: 'send(times, tag=REQUEST)' },
    { right: true, y: 420, s: 10.2, say: 'next chunk, or stop', code: 'send(…, tag=TASK|STOP)' },
  ]
  const busy = t >= 3.3 && t < 8.6
  const done = clamp01((t - 3.4) / 5) * CHUNK
  return (
    <svg width={400} height={430} viewBox="0 0 400 430" aria-hidden style={{ overflow: 'visible' }}>
      {[{ x: MX, a: 'manager', b: 'rank 0' }, { x: WX, a: 'worker', b: 'rank 1 of 7' }].map((h) => (
        <g key={h.a}>
          <rect x={h.x - 66} y={0} width={132} height={54} rx={12} fill="var(--panel)" stroke="var(--line-2)" strokeWidth={1.5} />
          <text x={h.x} y={24} textAnchor="middle" style={{ fill: 'var(--ink)', fontWeight: 700, fontSize: 18 }}>{h.a}</text>
          <text x={h.x} y={44} textAnchor="middle" className="tick-l">{h.b}</text>
          <line x1={h.x} x2={h.x} y1={54} y2={430} stroke="var(--line-2)" strokeWidth={1.5} strokeDasharray="4 6" />
        </g>
      ))}
      <rect x={WX - 7} y={158} width={14} height={216} rx={4} fill="var(--forager)" opacity={busy ? 0.9 : 0.15} />
      <text x={200} y={196} textAnchor="middle" style={{ fill: 'var(--ink-2)', fontSize: 16 }}>runs them one by one</text>
      {Array.from({ length: CHUNK }, (_, i) => {
        const x = 155 + (i % 5) * 18
        const y = 208 + Math.floor(i / 5) * 18
        const v = clamp01(done - i)
        return (
          <g key={i}>
            <rect x={x} y={y} width={14} height={14} rx={3} fill="var(--panel-2)" stroke="var(--line)" />
            {v > 0 && <rect x={x} y={y + 14 * (1 - v)} width={14} height={14 * v} rx={3} fill="var(--nectar)" fillOpacity={0.8} />}
          </g>
        )
      })}
      <text x={200} y={318} textAnchor="middle" className="tick-l">each square is one run</text>
      {msgs.map((m, i) => {
        const p = clamp01((t - m.s) / MSG)
        const [x1, x2] = m.right ? [MX, WX] : [WX, MX]
        const xe = x1 + (x2 - x1) * p
        const dir = m.right ? 1 : -1
        return (
          <g key={i} opacity={p > 0 ? 1 : 0.28}>
            <text x={200} y={m.y - 28} textAnchor="middle" style={{ fill: 'var(--ink)', fontSize: 16 }}>{m.say}</text>
            <text x={200} y={m.y - 10} textAnchor="middle" className="tick-l" style={{ fontSize: 13 }}>{m.code}</text>
            <line x1={x1} x2={x2} y1={m.y} y2={m.y} stroke="var(--line-2)" strokeWidth={1.5} strokeDasharray="3 5" />
            {p > 0 && <line x1={x1} x2={xe} y1={m.y} y2={m.y} stroke="var(--forager)" strokeWidth={2.5} />}
            {p > 0 && <polygon points={`${xe},${m.y} ${xe - dir * 11},${m.y - 6} ${xe - dir * 11},${m.y + 6}`} fill="var(--forager)" />}
            {p > 0 && p < 1 && <circle cx={xe} cy={m.y} r={7} fill="var(--forager)" opacity={0.35} />}
          </g>
        )
      })}
    </svg>
  )
}

type Tile = 'locked' | 'trying' | 'open' | 'emptied' | 'gaveup'
const TILE: Record<Tile, { label: string; border: string; bg: string; ink: string }> = {
  locked: { label: 'locked', border: '1.5px dashed var(--line-2)', bg: 'transparent', ink: 'var(--ink-3)' },
  trying: { label: 'being tried', border: '2px solid var(--forager)', bg: 'var(--forager-soft)', ink: 'var(--ink)' },
  open: { label: 'open', border: '2px solid var(--nectar)', bg: 'rgba(111, 211, 158, 0.28)', ink: 'var(--ink)' },
  emptied: { label: 'emptied', border: '1.5px solid rgba(111, 211, 158, 0.45)', bg: 'transparent', ink: 'var(--ink-3)' },
  gaveup: { label: 'gave up', border: '1.5px dashed var(--stuck)', bg: 'var(--stuck-soft)', ink: 'var(--stuck)' },
}

// ---- the same dashboard, but a real LLM attacking the mock range live (no recording) --------
interface LiveWorker { wid: number; state: string; svc: number | null; action: string | null; access: boolean; flag: boolean; got: number; dry: number }
interface LiveTick { tick: number; progress: number; calls: number | null; budget_cap: number; workers: LiveWorker[] }
type LiveBackend = 'auto' | 'gemini' | 'ollama'

const liveBadge = (w: number, small = false) => (
  <span style={{ display: 'block', lineHeight: 1.4, fontSize: small ? 11 : 13, fontWeight: 800, background: 'var(--forager)', color: '#1a1306', borderRadius: 7, padding: small ? '0 5px' : '2px 7px' }}>A{w + 1}</span>
)
const ACT: Record<string, string> = { probe: 'probing', enumerate: 'reading the banner', attempt_access: 'trying to log in', collect: 'collecting' }
const KIND: Record<string, string> = { DiminishingService: 'slow-payout service', FootholdService: 'locked service (single foothold)', LiveHttpService: 'live HTTP service' }
const kindLabel = (k?: string) => (k ? KIND[k] ?? 'service' : 'service')

// Networks where agents have to move; on some other seeds the flag is found in 3 steps and nobody leaves.
const LIVE_SEEDS = [11, 13, 12, 14]

/** Open an SSE run of demo_llm.run_demo and render each tick as it arrives. */
function LiveBoard({ regime }: { regime: Regime }) {
  const [backend, setBackend] = useState<LiveBackend>('auto')
  const [run, setRun] = useState(0)
  const left = useRef<Record<number, number>>({})   // the service each travelling agent walked away from
  const [status, setStatus] = useState<'idle' | 'running' | 'done' | 'error'>('idle')
  const [meta, setMeta] = useState<{ backend: string; services: number } | null>(null)
  const [snap, setSnap] = useState<LiveTick | null>(null)
  const [tiles, setTiles] = useState<Record<number, Tile>>({})
  const [cat, setCat] = useState<Record<number, { kind: string; prior: number }>>({})
  const [migrations, setMigrations] = useState(0)
  const [log, setLog] = useState<string[]>([])
  const [result, setResult] = useState<{ ticks: number; migrations: number; api_calls: number | null; solved: boolean } | null>(null)
  const [fallback, setFallback] = useState(false)
  const [hot, setHot] = useState<number | null>(null)   // service under the pointer, in either panel
  const esRef = useRef<EventSource | null>(null)

  const stop = () => { esRef.current?.close(); esRef.current = null }
  useEffect(() => stop, [])

  const start = (n: number) => {
    stop()
    setRun(n); left.current = {}
    setStatus('running'); setMeta(null); setSnap(null); setTiles({}); setCat({}); setMigrations(0); setLog([]); setResult(null); setFallback(false)
    const es = new EventSource(`/api/live?backend=${backend}&regime=${regime}&seed=${LIVE_SEEDS[n % LIVE_SEEDS.length]}`)
    esRef.current = es
    const addLog = (line: string) => setLog((l) => [line, ...l].slice(0, 5))
    const tile = (svcId: number, k: Tile) => setTiles((t) => ((t[svcId] === 'open' || t[svcId] === 'emptied') && k === 'trying' ? t : { ...t, [svcId]: k === 'gaveup' && t[svcId] && t[svcId] !== 'trying' ? 'emptied' : k }))
    es.onmessage = (ev) => {
      const e = JSON.parse(ev.data)
      switch (e.kind) {
        case 'meta': setMeta({ backend: e.backend, services: e.services }); addLog(`Model: ${e.backend}. ${e.workers} agents on ${e.services} services.`); break
        case 'catalog': setCat(Object.fromEntries((e.services as { svc: number; kind: string; prior: number }[]).map((s) => [s.svc, { kind: s.kind, prior: s.prior }]))); break
        case 'enter':
          tile(e.svc, 'trying')
          if (left.current[e.wid] !== undefined) addLog(`A${e.wid + 1} moved: ${svc(left.current[e.wid])} → ${svc(e.svc)}.`)
          delete left.current[e.wid]
          // show the arrival now: the next step's snapshot can be a slow model call away
          setSnap((q) => q && { ...q, workers: q.workers.map((w) => (w.wid === e.wid ? { ...w, state: 'working', svc: e.svc, action: null, access: false, flag: false, dry: 0 } : w)) })
          break
        case 'foothold': tile(e.svc, 'open'); addLog(`A${e.wid + 1} got a foothold on ${svc(e.svc)}.`); break
        case 'flag': addLog(`A${e.wid + 1} captured the crown-jewel flag on ${svc(e.svc)}!`); break
        case 'abandon': tile(e.svc, 'gaveup'); setMigrations((m) => m + 1); left.current[e.wid] = e.svc; addLog(`A${e.wid + 1} leaves ${svc(e.svc)}: ${!e.access ? 'still locked' : e.dry > 0 ? 'nothing more came in' : 'paying too little'}${e.dry > 0 ? ` after ${e.dry} dry steps` : ''}.`); break
        case 'tick': setSnap(e); break
        case 'result': setResult(e); setStatus('done'); addLog(e.solved ? `Done: flag captured in ${e.ticks} steps, ${e.migrations} moves.` : `Stopped at the ${e.ticks}-step cap.`); stop(); break
        case 'fallback': setFallback(true); addLog(`Model call failed, scripted moves used: ${e.message}`); break
        case 'error': addLog(`Error: ${e.message}`); setStatus('error'); stop(); break
      }
    }
    es.onerror = () => { stop(); setStatus('error'); addLog('Lost the live server. Restart it with ./run.sh, then try again.') }   // never auto-reconnect (would re-bill)
  }

  const running = status === 'running'
  const openCount = Object.values(tiles).filter((k) => k === 'open' || k === 'emptied').length
  const services = meta?.services ?? 16
  const geminiCalls = snap?.calls ?? result?.api_calls ?? null
  return (
    <motion.div key="live" className="row" style={{ alignItems: 'flex-start', gap: 32 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <div className="card" style={{ width: 840, padding: '20px 26px' }}>
        <div className="row" style={{ gap: 14, alignItems: 'center', flexWrap: 'wrap' }}>
          <Chips label="Model" value={backend} onChange={setBackend} options={[{ v: 'auto', label: 'Auto' }, { v: 'gemini', label: 'Gemini API' }, { v: 'ollama', label: 'Local (Ollama)' }]} />
          <button className="btn amber" onClick={() => start(run)} disabled={running}>{running ? 'Running…' : status === 'idle' ? '▶ Attack live' : '↺ Run again'}</button>
          <button className="btn" onClick={() => start(run + 1)} disabled={running}>New run</button>
          {running && <button className="btn" onClick={() => { stop(); setStatus('idle') }}>■ Stop</button>}
        </div>
        <div style={{ fontSize: 14, color: 'var(--ink-3)', marginTop: 10, minHeight: 20 }}>
          {fallback ? <b style={{ color: 'var(--stuck)' }}>The model did not answer every step; scripted moves filled in.</b> : meta?.backend === 'scripted' ? 'No model available: the scripted tactic is choosing the actions.' : meta ? <>Live on <b style={{ color: 'var(--ink)' }}>{meta.backend}</b>. A real model chooses each agent’s next action; nothing it says is executed.</> : status === 'running' ? 'Connecting to the model…' : 'A real LLM drives the agents against the in-process mock range. Steps appear as the model decides.'}
        </div>
        <div className="row" style={{ gap: 10, marginTop: 14 }}>
          {[{ k: 'Step', v: snap?.tick ?? 0 }, { k: 'Broken in', v: `${openCount}/${services}` }, { k: 'Moves', v: migrations },
            { k: 'Model calls', v: geminiCalls ?? '—' },
            { k: 'Status', v: status === 'running' ? 'running' : status === 'done' ? (result?.solved ? 'flag ✓' : 'stopped') : status }].map((s) => (
            <div key={s.k} style={{ flex: 1, background: 'var(--panel-2)', borderRadius: 10, padding: '8px 12px' }}>
              <div className="pill-k" style={{ fontSize: 11 }}>{s.k}</div>
              <div className="mono" style={{ fontSize: 21, fontWeight: 700, color: s.k === 'Status' && status === 'error' ? 'var(--stuck)' : 'var(--ink)' }}>{s.v}</div>
            </div>
          ))}
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '150px 120px 1fr 190px 64px', columnGap: 14, marginTop: 16, padding: '0 10px' }}>
          {['Agent', 'On', 'Doing', 'Nothing for', 'Got'].map((h) => <div key={h} className="pill-k" style={{ fontSize: 12, paddingBottom: 6 }}>{h}</div>)}
        </div>
        {(snap?.workers ?? []).map((w) => {
          const full = w.dry / (snap!.budget_cap || 16)
          const doing = w.state !== 'working' ? (w.state === 'switching' ? left.current[w.wid] === undefined ? 'moving on' : `left ${svc(left.current[w.wid])}, moving on` : 'idle')
            : w.flag ? 'flag captured' : w.dry > 0 && w.action === 'collect' ? 'nothing left to take' : ACT[w.action ?? ''] ?? w.action ?? 'just arrived'
          const tone = w.flag ? 'var(--nectar)' : w.state === 'switching' ? 'var(--stuck)' : w.state !== 'working' ? 'var(--ink-3)' : w.dry > 0 && w.action === 'collect' ? 'var(--ink-2)' : w.action === 'collect' ? 'var(--nectar)' : 'var(--ink)'
          return (
            <div key={w.wid} onMouseEnter={() => setHot(w.svc)} onMouseLeave={() => setHot(null)}
              style={{ display: 'grid', gridTemplateColumns: '150px 120px 1fr 190px 64px', columnGap: 14, alignItems: 'center', height: 38, padding: '0 10px', fontSize: 17, borderRadius: 10,
                background: w.state === 'switching' ? 'var(--stuck-soft)' : hot !== null && hot === w.svc ? 'var(--panel-2)' : 'transparent', transition: 'background 0.2s' }}>
              <span className="row" style={{ gap: 10, fontWeight: 600 }}>{liveBadge(w.wid)}Agent {w.wid + 1}</span>
              <span className="mono" style={{ fontSize: 15, color: w.svc == null ? 'var(--ink-3)' : 'var(--ink)' }}>{w.svc == null ? '—' : svc(w.svc)}</span>
              <span style={{ whiteSpace: 'nowrap', color: tone, fontWeight: tone === 'var(--ink)' ? 400 : 600 }}>{doing}</span>
              <span className="row" style={{ gap: 10 }}>
                <span style={{ flex: 1, height: 8, borderRadius: 4, background: 'var(--panel-2)', overflow: 'hidden' }}>
                  <span style={{ display: 'block', height: '100%', width: `${100 * Math.min(1, full)}%`, borderRadius: 4, transition: 'width 0.4s linear', background: full >= 0.75 ? 'var(--stuck)' : 'var(--forager)' }} />
                </span>
                <span className="mono" style={{ width: 46, fontSize: 14, color: full >= 0.75 ? 'var(--stuck)' : 'var(--ink-3)' }}>{w.dry}/{snap!.budget_cap}</span>
              </span>
              <span className="mono" style={{ fontSize: 15, color: w.got > 0 ? 'var(--nectar)' : 'var(--ink-3)' }}>{w.got.toFixed(0)}</span>
            </div>
          )
        })}
        {!snap && status !== 'error' && <div className="f-note" style={{ fontSize: 17, padding: '20px 10px', color: 'var(--ink-3)' }}>{running ? 'Waiting for the first step… a local model can take half a minute to load.' : 'Press Attack live to start a real run.'}</div>}
      </div>
      <div style={{ width: 536 }}>
        <div className="card" style={{ padding: '18px 16px 16px' }}>
          <div className="row" style={{ justifyContent: 'space-between', padding: '0 4px' }}>
            <span className="pill-k" style={{ fontSize: 12 }}>Services</span>
            <span style={{ fontSize: 15, color: 'var(--ink-2)' }}><b className="nectar-ink">{openCount}</b> of {services} broken into</span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: `repeat(${Math.min(8, services)}, 56px)`, gap: 8, marginTop: 14, justifyContent: 'center' }}>
            {Array.from({ length: services }, (_, s) => {
              const st = tiles[s] ?? 'locked'
              const k = TILE[st]
              const c = cat[s]
              const w = snap?.workers.find((x) => x.svc === s)
              const tip = [`${svc(s)} — ${kindLabel(c?.kind)}`, c ? `recon prior ${c.prior}` : null, `status: ${k.label}`,
                w ? `Agent ${w.wid + 1}: ${w.flag ? 'flag captured' : ACT[w.action ?? ''] ?? w.action ?? 'working'}` : null].filter(Boolean).join('\n')
              return (
                <div key={s} title={tip} onMouseEnter={() => setHot(s)} onMouseLeave={() => setHot(null)}
                  style={{ height: 40, borderRadius: 9, border: k.border, background: k.bg, boxShadow: hot === s ? '0 0 0 2px var(--ink)' : 'none', position: 'relative', cursor: 'help', transition: 'background 0.4s, border-color 0.4s, box-shadow 0.2s', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <span className="mono" style={{ fontSize: 13, color: k.ink }}>{svc(s)}</span>
                  {w && <span style={{ position: 'absolute', top: -10, right: -8 }}>{liveBadge(w.wid, true)}</span>}
                </div>
              )
            })}
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px 16px', marginTop: 16, padding: '0 4px', fontSize: 14, color: 'var(--ink-2)' }}>
            {(['locked', 'trying', 'open', 'emptied', 'gaveup'] as Tile[]).map((k) => (
              <span key={k} className="row" style={{ gap: 7 }}><i style={{ width: 16, height: 13, borderRadius: 4, border: TILE[k].border, background: TILE[k].bg }} />{TILE[k].label}</span>
            ))}
          </div>
        </div>
        <div className="row" style={{ gap: 12, marginTop: 18, fontSize: 15, color: 'var(--ink-3)' }}>
          <span>goal</span>
          <div className="p-bar" style={{ flex: 1 }}><i style={{ width: `${100 * (snap?.progress ?? 0)}%`, transition: 'width 0.5s linear' }} /></div>
          <span className="mono">step {snap?.tick ?? 0}</span>
        </div>
        <div className="card" style={{ marginTop: 14, padding: '12px 16px', minHeight: 120 }}>
          <span className="pill-k" style={{ fontSize: 12 }}>What just happened</span>
          <div style={{ marginTop: 8, display: 'grid', gap: 4 }}>
            {log.length === 0 ? <span style={{ fontSize: 15, color: 'var(--ink-3)' }}>…</span>
              : log.map((l, i) => <span key={i} style={{ fontSize: 15, color: i === 0 ? 'var(--ink)' : 'var(--ink-3)' }}>{l}</span>)}
          </div>
        </div>
      </div>
    </motion.div>
  )
}

/** Recorded GuardedMVT runs of the real scheduler; switching between them varies the replay. */
const PRESETS: { label: string; title: string; regime: Regime; sigma: number; seed: number }[] = [
  { label: 'A · locked', title: 'Locked services; a few hold most of the value', regime: 'constant', sigma: 1.2, seed: RSEED },
  { label: 'B · locked', title: 'Another network like A', regime: 'constant', sigma: 1.2, seed: 0 },
  { label: 'C · even', title: 'Locked services; the value is spread more evenly', regime: 'constant', sigma: 0.6, seed: 1 },
  { label: 'D · slow payout', title: 'Services pay out less and less over time', regime: 'diminishing', sigma: 1.2, seed: 3 },
]

/** What the viewer is following: one agent or one service. */
type Pick = { kind: 'agent' | 'service'; i: number }

export function Together({ build }: ScreenProps) {
  const [mode, setMode] = useState<'replay' | 'live'>('replay')
  const [liveRegime, setLiveRegime] = useState<Regime>('constant')
  const [preset, setPreset] = useState(0)
  const [hover, setHover] = useState<Pick | null>(null)
  const [pinned, setPinned] = useState<Pick | null>(null)
  const { data: p } = usePagp()
  const fg = p ? figures(p) : null
  const P = PRESETS[preset]
  const { data: tr, error } = useLoad(() => fetchTrace(P.regime, P.sigma, 'guarded', P.seed), [preset])
  const d = useMemo(() => (tr ? derive(tr) : null), [tr])
  const evs = useMemo(() => (tr && d ? events(tr, d) : []), [tr, d])
  const bd = useMemo(() => (d ? board(d) : null), [d])
  // things of the same kind at the same step are told as one moment
  const moments = useMemo(() => {
    const m = new Map<string, Ev[]>()
    for (const e of evs) m.set(`${e.f}-${e.kind}`, [...(m.get(`${e.f}-${e.kind}`) ?? []), e])
    return [...m.values()]
  }, [evs])
  const pl = usePlayer(d ? LEAD + (d.n - 1) / RFPS + TAIL : 1, !!d)
  useEffect(() => { pl.stop(); pl.play(); setPinned(null) }, [preset])  // eslint-disable-line react-hooks/exhaustive-deps
  const f = d ? Math.floor(Math.max(0, Math.min(d.n - 1, (pl.t - LEAD) * RFPS))) : 0
  const past = moments.filter((g) => g[0].f <= f)
  const now = past[past.length - 1]
  const msg = now ? say(now) : P.regime === 'constant' ? { head: 'Eight agents start on eight locked services.', line: 'Each service opens only when a login works.', tone: 'var(--ink)' }
    : { head: 'Eight agents start on eight services.', line: 'Each one pays out less and less as it is emptied.', tone: 'var(--ink)' }
  const zoom = build === 2
  const heads = ['Putting it together: one attack, start to finish.', 'Forager tells each agent when to give up.', 'To test it, we need thousands of runs like this.']
  const sups = [
    'A recorded run of the real scheduler: 8 agents try to break into 40 services.',
    `Watch the meter: when nothing has come in for ${BUDGET} steps, the agent moves on.`,
    'MPI shares the full version out to workers. The GPU runs a simpler version, all at once.',
  ]
  if (error) return <Frame head={heads[build]} support={sups[build]}><p className="f-note" style={{ fontSize: 20 }}>{error}</p></Frame>

  // the dashboard at step f
  const W = d?.W ?? 0
  const gaveUp = new Set(evs.filter((e) => e.kind === 'locked' && e.f <= f).map((e) => e.s))
  const on = new Map<number, number>()
  for (let w = 0; w < W; w++) { const s = d!.cell[f * W + w]; if (s >= 0) on.set(s, w) }
  const tile = (s: number): Tile => {
    const open = d!.openAt[s] <= f
    if (!open) return on.has(s) ? 'trying' : gaveUp.has(s) ? 'gaveup' : 'locked'
    return d!.collected[f * d!.S + s] < tr!.services[s].v - 1e-6 ? 'open' : 'emptied'
  }
  const opened = d ? d.openAt.filter((k) => k <= f).length : 0
  const leftCount = evs.filter((e) => (e.kind === 'empty' || e.kind === 'locked' || e.kind === 'slow') && e.f <= f).length
  const stuckNow = d && bd ? Array.from({ length: W }, (_, w) => w).filter((w) => d.cell[f * W + w] >= 0 && bd.dry[f * W + w] >= BUDGET).length : 0
  // the services each agent has worked on so far, in order; following one agent or service lights up the other side
  const path = (w: number) => {
    const out: number[] = []
    for (let k = 0; k <= f; k++) { const s = d!.cell[k * W + w]; if (s >= 0 && s !== out[out.length - 1]) out.push(s) }
    return out
  }
  const paths = d ? Array.from({ length: W }, (_, w) => path(w)) : []
  const pick = hover ?? pinned
  const linked = (w: number, s: number) => paths[w].includes(s)
  const rowDim = (w: number) => !!pick && (pick.kind === 'agent' ? pick.i !== w : !linked(w, pick.i))
  const tileDim = (s: number) => !!pick && (pick.kind === 'service' ? pick.i !== s : !linked(pick.i, s))
  const follow = (kind: Pick['kind'], i: number) => ({
    onMouseEnter: () => setHover({ kind, i }), onMouseLeave: () => setHover(null),
    onClick: () => setPinned((q) => (q?.kind === kind && q.i === i ? null : { kind, i })),
    'aria-pressed': pinned?.kind === kind && pinned.i === i,
  })
  const story = () => {
    if (!pick || !d || !tr || !bd) return { head: 'Follow an agent or a service', line: 'Point at a row or a tile. Click to keep it.' }
    if (pick.kind === 'agent') {
      const seen = paths[pick.i].map(svc)
      return { head: `Agent ${pick.i + 1}: ${bd.got[f * W + pick.i].toFixed(0)} collected`, line: `${seen.length > 5 ? '… → ' : ''}${seen.slice(-5).join(' → ')}` }
    }
    const ws = paths.flatMap((_, w) => (linked(w, pick.i) ? [w] : []))
    return { head: `${svc(pick.i)}: ${TILE[tile(pick.i)].label}`,
      line: `${d.collected[f * d.S + pick.i].toFixed(0)} of ${tr.services[pick.i].v.toFixed(0)} taken. ${ws.length ? `Tried by ${agents(ws).replace(/^A/, 'a')}.` : 'Nobody has tried it yet.'}` }
  }
  const seekTo = (k: number) => pl.seek(LEAD + k / RFPS + 0.01)
  const upcoming = moments.find((g) => g[0].f > f)
  const row = (w: number) => {
    const i = f * W + w
    const s = d!.cell[i]
    const fresh = evs.filter((e) => e.w === w && e.kind !== 'goal' && e.f <= f && f - e.f < FRESH).pop()
    const where = s >= 0 ? svc(s) : `→ ${svc(d!.to[i])}`
    const doing = fresh ? TAG[fresh.kind](svc(fresh.s))
      : s < 0 ? { text: `on the way to ${svc(d!.to[i])}`, tone: 'var(--ink-3)' }
        : d!.openAt[s] > f ? { text: 'trying to log in', tone: 'var(--ink-2)' }
          : bd!.dry[i] === 0 ? { text: 'collecting', tone: 'var(--nectar)' }
            : { text: 'nothing left to take', tone: 'var(--ink-2)' }
    return { where, doing, dry: s >= 0 ? bd!.dry[i] : 0, got: bd!.got[i] }
  }
  const COLS = '150px 92px 240px 1fr 64px'
  const SOFT: Record<string, string> = { 'var(--nectar)': 'rgba(111, 211, 158, 0.14)', 'var(--forager)': 'var(--forager-soft)', 'var(--stuck)': 'var(--stuck-soft)' }
  const badge = (w: number, big = false) => (
    <span style={{ display: 'block', lineHeight: 1.4, fontSize: big ? 14 : 11, fontWeight: 800, background: 'var(--forager)', color: '#1a1306', borderRadius: 7, padding: big ? '3px 8px' : '0 5px' }}>A{w + 1}</span>
  )
  return (
    <Frame head={heads[build]} support={sups[build]}>
      {!zoom && <div className="row" style={{ gap: 18, height: 52, marginTop: -68, marginBottom: 14 }}>
            <Chips label="View" value={mode} onChange={setMode} options={[{ v: 'replay', label: 'Recorded replay' }, { v: 'live', label: 'Live (real LLM)' }]} />
            {mode === 'live' && <Chips label="Services" value={liveRegime} onChange={setLiveRegime} options={[{ v: 'constant', label: 'Locked services' }, { v: 'diminishing', label: 'Slow payout' }]} />}
        {mode === 'replay' && <Chips label="Scenario" value={preset} onChange={setPreset} options={PRESETS.map((pr, i) => ({ v: i, label: pr.label, title: pr.title }))} />}
            {mode === 'replay' && <div className="row" style={{ gap: 10, marginLeft: 'auto' }}>
              {[{ k: 'Step', v: f }, { k: 'Broken in', v: `${opened}/40` }, { k: 'Agents left', v: leftCount }, { k: 'Stuck now', v: stuckNow }].map((st) => (
                <div key={st.k} style={{ background: 'var(--panel-2)', borderRadius: 10, padding: '3px 14px', minWidth: 86 }}>
                  <div className="pill-k" style={{ fontSize: 11 }}>{st.k}</div>
                  <div className="mono" style={{ fontSize: 20, fontWeight: 700, color: st.k === 'Stuck now' && stuckNow > 0 ? 'var(--stuck)' : 'var(--ink)' }}>{st.v}</div>
                </div>
              ))}
            </div>}
          </div>}
      <AnimatePresence mode="wait">
        {!zoom && mode === 'live' ? (
          <LiveBoard key={liveRegime} regime={liveRegime} />
        ) : !zoom ? (
          <motion.div key="board" style={{ display: 'grid', gap: 12 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="row" style={{ alignItems: 'flex-start', gap: 32 }}>
            <div className="card" style={{ width: 840, padding: '16px 26px' }}>
              <div style={{ borderLeft: `4px solid ${msg.tone}`, paddingLeft: 14, height: 56, transition: 'border-color 0.3s' }}>
                <motion.div key={now ? `${now[0].f}-${now[0].kind}` : 'start'} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}>
                  <div style={{ fontSize: 23, fontWeight: 700, color: msg.tone }}>{msg.head}</div>
                  <div style={{ fontSize: 16, color: 'var(--ink-3)', marginTop: 2 }}>{msg.line}</div>
                </motion.div>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: COLS, columnGap: 14, marginTop: 14, padding: '0 10px' }}>
                {['Agent', 'On', 'Doing', 'Nothing for', 'Got'].map((h, k) => (
                  <div key={h} className="pill-k" style={{ fontSize: 12, paddingBottom: 6, color: k === 3 && build === 1 ? 'var(--forager)' : undefined }}>{h}</div>
                ))}
              </div>
              {d && bd && Array.from({ length: W }, (_, w) => {
                const r = row(w)
                const full = r.dry / BUDGET
                const hot = SOFT[r.doing.tone]
                return (
                  <button key={w} type="button" {...follow('agent', w)} style={{ display: 'grid', gridTemplateColumns: COLS, columnGap: 14, alignItems: 'center', width: '100%', height: 36, padding: '0 10px', borderRadius: 10, border: 0, textAlign: 'left', cursor: 'pointer',
                    background: hot && r.doing.text !== 'collecting' ? hot : pick?.kind === 'agent' && pick.i === w ? 'var(--panel-2)' : 'transparent', opacity: rowDim(w) ? 0.35 : 1, transition: 'background 0.35s, opacity 0.2s', fontSize: 17 }}>
                    <span className="row" style={{ gap: 10, fontWeight: 600 }}>{badge(w, true)}Agent {w + 1}</span>
                    <span className="mono" style={{ fontSize: 15, color: r.where.startsWith('→') ? 'var(--ink-3)' : 'var(--ink)' }}>{r.where}</span>
                    <span style={{ color: r.doing.tone, fontWeight: hot ? 700 : 400 }}>{r.doing.text}</span>
                    <span className="row" style={{ gap: 10 }}>
                      <span style={{ flex: 1, height: 8, borderRadius: 4, background: 'var(--panel-2)', overflow: 'hidden' }}>
                        <span style={{ display: 'block', height: '100%', width: `${100 * full}%`, borderRadius: 4, transition: 'width 0.5s linear, background 0.3s',
                          background: full >= 0.75 ? 'var(--stuck)' : 'var(--forager)' }} />
                      </span>
                      <span className="mono" style={{ width: 46, fontSize: 14, color: full >= 0.75 ? 'var(--stuck)' : 'var(--ink-3)' }}>{r.dry}/{BUDGET}</span>
                    </span>
                    <span className="mono" style={{ fontSize: 15, color: r.got > 0 ? 'var(--nectar)' : 'var(--ink-3)' }}>{r.got.toFixed(0)}</span>
                  </button>
                )
              })}
            </div>
            <div style={{ width: 536 }}>
              <div className="card" style={{ padding: '14px 16px' }}>
                <div className="row" style={{ justifyContent: 'space-between', padding: '0 4px' }}>
                  <span className="pill-k" style={{ fontSize: 12 }}>Services</span>
                  <span style={{ fontSize: 15, color: 'var(--ink-2)' }}><b className="nectar-ink">{opened}</b> of 40 broken into</span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(8, 56px)', gap: 8, marginTop: 12, justifyContent: 'center' }}>
                  {tr && d && tr.services.map((_, s) => {
                    const st = tile(s)
                    const k = TILE[st]
                    const w = on.get(s)
                    return (
                      <button key={s} type="button" {...follow('service', s)} style={{ height: 38, padding: 0, borderRadius: 9, border: k.border, background: k.bg, position: 'relative', cursor: 'pointer',
                        opacity: tileDim(s) ? 0.3 : 1, boxShadow: pick && !tileDim(s) ? '0 0 0 2px var(--ink)' : 'none', transition: 'background 0.4s, border-color 0.4s, opacity 0.2s, box-shadow 0.2s',
                        display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                        <span className="mono" style={{ fontSize: 13, color: k.ink }}>{svc(s)}</span>
                        {w !== undefined && <span style={{ position: 'absolute', top: -10, right: -8 }}>{badge(w)}</span>}
                      </button>
                    )
                  })}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px 16px', marginTop: 12, padding: '0 4px', fontSize: 14, color: 'var(--ink-2)' }}>
                  {(['locked', 'trying', 'open', 'emptied', 'gaveup'] as Tile[]).map((k) => (
                    <span key={k} className="row" style={{ gap: 7 }}><i style={{ width: 16, height: 13, borderRadius: 4, border: TILE[k].border, background: TILE[k].bg }} />{TILE[k].label}</span>
                  ))}
                </div>
              </div>
              <div className="row" style={{ gap: 12, marginTop: 10, fontSize: 15, color: 'var(--ink-3)' }}>
                <span>goal</span>
                <div className="p-bar" style={{ flex: 1 }}><i style={{ width: `${100 * (d?.progress[f] ?? 0)}%`, transition: 'width 0.5s linear' }} /></div>
                <span className="mono">{Math.round(100 * (d?.progress[f] ?? 0))}%</span>
              </div>
              <div style={{ marginTop: 6, height: 48, lineHeight: 1.4, whiteSpace: 'nowrap' }}>
                <div style={{ fontSize: 17, fontWeight: 700, color: pick ? 'var(--ink)' : 'var(--ink-2)' }}>{story().head}</div>
                <div style={{ fontSize: 15, color: 'var(--ink-3)' }}>{story().line}</div>
              </div>
            </div>
            </div>
            <div className="row" style={{ gap: 12 }}>
              <button className="btn amber" style={{ width: 138 }} onClick={pl.state === 'playing' ? pl.pause : pl.play} disabled={!d}>
                {pl.state === 'playing' ? '❚❚ Pause' : pl.ended ? '↺ Play again' : pl.state === 'paused' ? '▶ Resume' : '▶ Play'}
              </button>
              <button className="btn" onClick={pl.stop} disabled={!d || pl.state === 'stopped'}>■ Stop</button>
              <button className="btn" onClick={() => upcoming && seekTo(upcoming[0].f)} disabled={!upcoming}>Next event</button>
              <div style={{ position: 'relative', flex: 1, height: 40, marginLeft: 8 }}>
                {d && moments.map((g) => (
                  <i key={`${g[0].f}-${g[0].kind}`} aria-hidden style={{ position: 'absolute', top: 0, left: `calc(8px + (100% - 16px) * ${g[0].f / (d.n - 1)} - 2px)`, width: 4, height: 10, borderRadius: 2,
                    background: say(g).tone, opacity: g[0].f <= f ? 1 : 0.4 }} />
                ))}
                {/* blur on release, so the arrow keys go back to changing slides */}
                <input type="range" aria-label="Step" min={0} max={d ? d.n - 1 : 1} value={f} disabled={!d}
                  onChange={(e) => seekTo(Number(e.target.value))} onPointerUp={(e) => e.currentTarget.blur()}
                  style={{ position: 'absolute', left: 0, top: 14, width: '100%', height: 20, margin: 0, accentColor: 'var(--forager)', cursor: 'pointer' }} />
              </div>
              <span className="mono" style={{ fontSize: 15, color: 'var(--ink-3)' }}>step {f}/{d ? d.n - 1 : 0}</span>
            </div>
          </motion.div>
        ) : (
          <motion.div key="scale" className="row" style={{ alignItems: 'flex-start', gap: 90 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <MpiChat />
            <div style={{ display: 'grid', gap: 16, width: 780 }}>
              <div className="card" style={{ padding: '20px 26px' }}>
                <div className="k">MPI</div>
                <h3 style={{ marginTop: 6, fontSize: 27 }}>The full version, shared out</h3>
                <p>The manager hands out {CHUNK} runs at a time; free workers ask for more.</p>
                <p className="forager-ink" style={{ fontWeight: 700 }}>{fg ? `${fg.mpi7.toFixed(1)}× faster with 7 workers` : ''}</p>
              </div>
              <div className="card" style={{ padding: '20px 26px' }}>
                <div className="k">GPU</div>
                <h3 style={{ marginTop: 6, fontSize: 27 }}>A simpler version, thousands at once</h3>
                <div style={{ marginTop: 14 }}><MiniLanes /></div>
                <p>Every run is a lane; all lanes step together. Separate from MPI.</p>
                <p className="forager-ink" style={{ fontWeight: 700 }}>{fg ? `${Math.round(fg.gpuX)}× faster than plain Python` : ''}</p>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </Frame>
  )
}

// ---- the close ------------------------------------------------------------------------------
export function EndPagp({ build }: ScreenProps) {
  const { data: p } = usePagp()
  const f = p ? figures(p) : null
  const items = [
    'Leaving a task at the right moment is load balancing that tunes itself.',
    `Independent runs fit GPU lanes: ${f ? Math.round(f.gpuX) : '…'}× faster than plain Python.`,
    `Letting idle processes pull work: ${f ? f.mpi7.toFixed(1) : '…'}× with ${WORKERS} workers.`,
  ]
  const limits = ['Timing the CUDA kernel on a real NVIDIA GPU.', 'MPI across more than one machine.', 'Parallelism inside one run: its steps are sequential.']
  return <End build={build} items={items} limits={limits} />
}

// ---- the talk, served at /pagp --------------------------------------------------------------
const TitlePagp = (p: ScreenProps) => (
  <Title {...p} sub="Parallel scheduling for AI agents, accelerated with a GPU and MPI" venue="PAGP (CS372IA) · COURSE PROJECT" credits={false} />
)

const TeamPagp = (p: ScreenProps) => (
  <Team {...p}
    heads={['Eight agents work in parallel on forty services.', 'A few services hold most of the value.', 'When should an agent move to another service?']}
    sups={[
      'Each agent is a worker; each service is a task in a security test of a network.',
      'Green shows what each one holds. The agents cannot see it in advance.',
      'A load-balancing question. Red: an agent stuck on a service that has run dry.',
    ]} />
)

export const talk: Talk = {
  path: 'pagp',
  title: 'Forager · PAGP',
  chapters: ['Problem', 'Idea', 'Try it', 'GPU', 'MPI', 'Results'],
  screens: [
    { id: 'start', chapter: -1, steps: [], cta: 'Start', C: TitlePagp },
    { id: 'team', chapter: 0, steps: ['Show the value', 'Let them work'], cta: 'How it is done today', C: TeamPagp },
    { id: 'timeout', chapter: 0, steps: ['Two kinds of service', 'Pick the wrong limit'], cta: 'A better idea', C: Timeout },
    { id: 'bee', chapter: 1, steps: ['When does it leave?'], cta: 'Same idea for agents', C: Bee },
    { id: 'rule', chapter: 1, steps: ['Add the rule'], cta: 'The catch', C: Rule },
    { id: 'locked', chapter: 1, steps: ['Use the rule there'], cta: 'Our fix', C: Locked },
    { id: 'guard', chapter: 1, steps: ['Does it work?'], cta: 'Try it yourself', C: Guard },
    { id: 'play', chapter: 2, steps: [], cta: 'Testing it at scale', C: Play },
    { id: 'lanes', chapter: 3, steps: ['Put them on the GPU', 'What about if-statements?'], cta: 'How fast is it?', C: Lanes },
    { id: 'batch', chapter: 3, steps: ['Same code on the CPU'], cta: 'Bigger is not always better', C: Batch },
    { id: 'lockstep', chapter: 3, steps: [], cta: 'A hand-written kernel', C: Lockstep },
    { id: 'cuda', chapter: 3, steps: ['Does it agree?'], cta: 'What the GPU found', C: Cuda },
    { id: 'gpusweep', chapter: 3, steps: [], cta: 'The full scheduler', C: GpuSweep },
    { id: 'mpi', chapter: 4, steps: ['How well does it scale?'], cta: 'Putting it together', C: Mpi },
    { id: 'together', chapter: 5, steps: ['Why do agents leave?', 'Running thousands of runs'], cta: 'The results', C: Together },
    { id: 'both', chapter: 5, steps: ['Add Forager'], cta: 'Wrap up', C: Both },
    { id: 'end', chapter: 6, steps: ['Not shown yet', 'Questions'], cta: '', C: EndPagp },
  ],
}
