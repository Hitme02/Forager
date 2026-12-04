// Shapes of the data the deck reads: demo/export.py writes them, demo/engine.py serves traces live.

export type Regime = 'diminishing' | 'constant'
export type PolicyKey = 'tuned' | 't8' | 't60' | 'guarded' | 'mvt'

export interface Frame {
  /** service each worker is on, or -1 while it is moving to a new one */
  w: number[]
  /** services whose collected value changed this tick: [service, collected so far] */
  c: [number, number][]
  /** services first opened this tick (locked targets) */
  o: number[]
}

export interface Trace {
  regime: Regime
  sigma: number
  policy: PolicyKey
  label: string
  seed: number
  switch_cost: number
  cap: number
  services: { v: number }[]
  target: number
  total: number
  result: { solved: boolean; ticks: number; switches: number }
  frames: Frame[]
  origin?: 'live' | 'recorded'
}

interface Cell { solve: number; ticks: number | null }
export interface RobustRow { key: string; label: string; dim: Cell; con: Cell }
export interface SweepPoint { sigma: number; pct: number; lo: number; hi: number; p: number; win: number; n: number }
export interface LlmRow {
  key: string
  label: string
  dim: { pct: number; lo: number; hi: number; solve: number }
  con: { guarded_solve: number; mvt_solve: number; guarded_ticks: number; reuse_ticks: number }
  fallback_pct: number
}
interface LiveRun { target: number; fixed: number; guarded: number; mvt: number; guarded_pct: number; mvt_slower_pct: number }

export interface Results {
  robust: {
    policies: RobustRow[]
    seeds: number
    mvt_con_solved: number
    mvt_con_switches: number
    scenarios_solved: { guarded: number; dyn: number; learned: number }
  }
  sweep: { mvt: SweepPoint[]; guarded: SweepPoint[]; crossover: number }
  llm: LlmRow[]
  live: { checks: number; failures: number; t80: LiveRun; t90: LiveRun; services: number; workers: number; seeds: number; model: string }
  safety: {
    example: { model: string; payload: string; reply: string; ran: string }
    queries: number; repeated: number; executed: number; episodes: number; actions: number
    off_menu: number; out_of_scope: number; solved: number; fail_closed: [number, number]; fuzz: number; fuzz_bad: number
  }
  parallel: { gpu_eps: number; gpu_speedup: number; gpu_hw: string; mpi_speedup: number; mpi_workers: number }
  range0: { values: number[]; top8_share: number }
}

export interface GpuRun { device: string; gpu_eps: number; cpu_eps: number; speedup: number; batch: number; gpu_s: number; cpu_episodes: number }
