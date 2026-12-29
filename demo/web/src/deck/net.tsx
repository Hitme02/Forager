// The deck's picture of a network. Each service is a server box whose green liquid is the value
// still to collect; each agent is a small robot standing on the box it works on. Value flows up
// into the robot as sparks while it collects. A robot that gets nothing turns red and dozes off.
// When it leaves, it walks a dashed path to its next box, which is outlined while it travels.
import { useEffect, useState, type CSSProperties, type ReactNode } from 'react'
import type { Derived } from '../lib/trace'
import type { Trace } from '../lib/types'

export type Tone = 'forager' | 'timeout' | 'plain' | 'neutral'
export const TONE: Record<Tone, string> = {
  forager: 'var(--forager)', timeout: 'var(--timeout)', plain: 'var(--plain)', neutral: 'var(--ink)',
}

export type Mood = 'ok' | 'stuck' | 'walk'

/** A robot whose feet are at (x, y). About 26 x 44 units before scaling. */
export function Robot({ x = 0, y = 0, s = 1, color = 'var(--ink)', mood = 'ok', z = true }: {
  x?: number; y?: number; s?: number; color?: string; mood?: Mood; z?: boolean
}) {
  const c = mood === 'stuck' ? 'var(--stuck)' : color
  return (
    <g transform={`translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${s})`}>
      <g transform={mood === 'walk' ? 'rotate(9)' : undefined}>
        <line x1={0} y1={-33} x2={0} y2={-39} stroke={c} strokeWidth={2.2} strokeLinecap="round" />
        <circle cx={0} cy={-40.5} r={3} fill={c} />
        <rect x={-13} y={-33} width={26} height={20} rx={6} fill={c} />
        <rect x={-9.5} y={-29.5} width={19} height={11.5} rx={4} fill="var(--stage)" />
        {mood === 'stuck' ? (
          <g stroke={c} strokeWidth={2.2} strokeLinecap="round">
            <line x1={-6.6} x2={-2} y1={-23.5} y2={-23.5} /><line x1={2} x2={6.6} y1={-23.5} y2={-23.5} />
          </g>
        ) : (
          <g fill={c}><circle cx={-4.2} cy={-23.8} r={2.5} /><circle cx={4.2} cy={-23.8} r={2.5} /></g>
        )}
        <rect x={-8.5} y={-11.5} width={17} height={10} rx={3} fill={c} />
        <rect x={-7} y={-1.5} width={5} height={2.5} rx={1} fill={c} />
        <rect x={2} y={-1.5} width={5} height={2.5} rx={1} fill={c} />
      </g>
      {mood === 'stuck' && z && (
        <g className="zz" style={{ fill: 'var(--stuck)' }}>
          <text x={12} y={-40} style={{ fontSize: 13, fontWeight: 800 }}>z</text>
          <text x={20} y={-50} style={{ fontSize: 10, fontWeight: 800 }}>z</text>
        </g>
      )}
    </g>
  )
}

export function Lock({ x, y, s }: { x: number; y: number; s: number }) {
  return (
    <g className="lock" transform={`translate(${x} ${y})`}>
      <path d={`M ${-s * 0.6} ${-s * 0.1} V ${-s * 0.62} A ${s * 0.6} ${s * 0.6} 0 0 1 ${s * 0.6} ${-s * 0.62} V ${-s * 0.1}`} fill="none" />
      <rect x={-s} y={-s * 0.12} width={s * 2} height={s * 1.5} rx={s * 0.28} />
      <circle cx={0} cy={s * 0.55} r={s * 0.2} className="hole" />
    </g>
  )
}

/** One server box. `level` is the share of value left (0 to 1), drawn as liquid. */
export function Box({ x, y, s, level, locked, hidden, busy, stuck, target, flash, color, lin }: {
  x: number; y: number; s: number; level: number; locked?: boolean; hidden?: boolean
  busy?: boolean; stuck?: boolean; target?: boolean; flash?: boolean; color?: string
  /** draw the level as is; maps use a square root so that small services stay visible */
  lin?: boolean
}) {
  const inset = Math.max(4, s * 0.09)
  const iw = s - inset * 2
  const lv = Math.max(0, Math.min(1, level))
  const h = locked || hidden ? 0 : iw * (lin ? lv : Math.sqrt(lv))
  return (
    <g>
      <rect x={x} y={y} width={s} height={s} rx={s * 0.17}
        className={`box${busy ? ' busy' : ''}${stuck ? ' stuck' : ''}${locked ? ' locked' : ''}`} />
      {h > 0.5 && (
        <g>
          <rect x={x + inset} y={y + inset + iw - h} width={iw} height={h} rx={Math.min(s * 0.1, h / 2)} className="liquid" />
          <line x1={x + inset + 3} x2={x + inset + iw - 3} y1={y + inset + iw - h + 1} y2={y + inset + iw - h + 1} className="surface" />
        </g>
      )}
      {locked && <Lock x={x + s / 2} y={y + s / 2 - s * 0.06} s={s * 0.2} />}
      {hidden && !locked && <text x={x + s / 2} y={y + s / 2 + s * 0.13} textAnchor="middle" className="unknown" style={{ fontSize: s * 0.38 }}>?</text>}
      {target && <rect x={x - 4} y={y - 4} width={s + 8} height={s + 8} rx={s * 0.22} fill="none" stroke={color} strokeWidth={2} strokeDasharray="5 4" />}
      {flash && <rect x={x - 6} y={y - 6} width={s + 12} height={s + 12} rx={s * 0.24} className="flash" />}
    </g>
  )
}

export interface Grid { pts: { x: number; y: number }[]; s: number; width: number; height: number; top: number }

/** `S` boxes of size `s`, `cols` across. Rows leave room above each box for a robot. */
export function gridLayout(S: number, cols: number, s: number, gapX = s * 0.3, gapY = s * 0.62): Grid {
  const rows = Math.ceil(S / cols)
  const top = s * 0.62
  const pts = Array.from({ length: S }, (_, i) => ({ x: (i % cols) * (s + gapX), y: top + Math.floor(i / cols) * (s + gapY) }))
  return { pts, s, top, width: cols * s + (cols - 1) * gapX, height: top + rows * s + (rows - 1) * gapY }
}

export interface CellView { level: number; locked?: boolean; flash?: boolean; busy?: boolean; stuck?: boolean; target?: boolean }
export interface AgentView {
  x: number; y: number; mood: Mood; gain?: boolean
  /** while walking: the rest of the path, from here (a) by the bend (c) to the new box (b) */
  trail?: { ax: number; ay: number; cx: number; cy: number; bx: number; by: number }
}

export function NetMap({ grid, cells, agents, tone = 'neutral', hidden, frame = 0, robot = 0.78 }: {
  grid: Grid; cells: CellView[]; agents: AgentView[]; tone?: Tone; hidden?: boolean; frame?: number; robot?: number
}) {
  const { s, pts } = grid
  const color = TONE[tone]
  return (
    <svg className="net" width={grid.width + 8} height={grid.height + 8}
      viewBox={`-4 -4 ${grid.width + 8} ${grid.height + 8}`} aria-hidden>
      {pts.map((p, i) => <Box key={i} x={p.x} y={p.y} s={s} {...cells[i]} hidden={hidden} color={color} />)}
      {agents.map((a, i) => a.trail && (
        <path key={`t${i}`} d={`M ${a.trail.ax} ${a.trail.ay} Q ${a.trail.cx} ${a.trail.cy} ${a.trail.bx} ${a.trail.by}`}
          fill="none" stroke={color} strokeWidth={2.5} strokeDasharray="2 7" strokeLinecap="round" opacity={0.6} />
      ))}
      {agents.map((a, i) => a.gain && (
        <g key={`g${i}-${frame}`}>
          <circle cx={a.x - 5} cy={a.y + 6} r={3} className="spark" />
          <circle cx={a.x + 6} cy={a.y + 10} r={2.4} className="spark late" />
        </g>
      ))}
      {agents.map((a, i) => <Robot key={i} x={a.x} y={a.y} s={robot} color={color} mood={a.mood} />)}
    </svg>
  )
}

/** Boxes and robots of a recorded run at frame `ft`, which may fall between two frames: then the
 *  liquid levels and the walking robots are blended between them, so walks glide. */
export function netAt(t: Trace, d: Derived, ft: number, grid: Grid, opts: { showStuck?: boolean } = {}) {
  const last = d.n - 1
  const at = Math.max(0, Math.min(last, ft))
  const fr = Math.floor(at)
  const nx = Math.min(last, fr + 1)
  const r = at - fr
  const { s, pts } = grid
  const showStuck = opts.showStuck !== false
  const top = (i: number) => ({ x: pts[i].x + s / 2, y: pts[i].y - 1 })
  // a walk in progress at frame k: from service a to service b, u of the way
  const walk = (k: number, w: number) => {
    const i = k * d.W + w
    if (d.cell[i] >= 0) return null
    const a = Math.max(0, d.from[i])
    return { a, b: d.to[i] >= 0 ? d.to[i] : a, u: d.along[i] }
  }
  const busy = new Set<number>()
  const stuckOn = new Set<number>()
  const target = new Set<number>()
  const agents: AgentView[] = []
  for (let w = 0; w < d.W; w++) {
    const k = fr * d.W + w
    const m0 = walk(fr, w)
    const m1 = nx > fr ? walk(nx, w) : null
    let m: { a: number; b: number; u: number } | null = null
    if (m0 && m1) m = { ...m0, u: m0.u + (m1.u - m0.u) * r }
    else if (m0) m = { ...m0, u: m0.u + (1 - m0.u) * r }
    else if (m1 && r > 0) m = { ...m1, u: m1.u * r }
    if (!m) {
      const c = d.cell[k]
      busy.add(c)
      const stuck = showStuck && d.stuck[k] === 1
      if (stuck) stuckOn.add(c)
      const gain = fr > 0 && d.collected[fr * d.S + c] - d.collected[(fr - 1) * d.S + c] > 1e-9
      agents.push({ ...top(c), mood: stuck ? 'stuck' : 'ok', gain })
      continue
    }
    target.add(m.b)
    const a = top(m.a)
    const b = top(m.b)
    const u = Math.max(0, Math.min(1, m.u))
    const cx = (a.x + b.x) / 2
    const cy = Math.min(a.y, b.y) - s * 0.55 - Math.abs(b.x - a.x) * 0.08
    const v = 1 - u
    const x = v * v * a.x + 2 * v * u * cx + u * u * b.x
    const y = v * v * a.y + 2 * v * u * cy + u * u * b.y
    // the trail shows only the way still to go: the part of the arc from here to the new box
    agents.push({ x, y, mood: 'walk', trail: { ax: x, ay: y, cx: v * cx + u * b.x, cy: v * cy + u * b.y, bx: b.x, by: b.y } })
  }
  const locked = t.regime === 'constant'
  const cells: CellView[] = t.services.map((sv, i) => {
    const got = d.collected[fr * d.S + i] + (d.collected[nx * d.S + i] - d.collected[fr * d.S + i]) * r
    return {
      level: (sv.v - got) / d.vmax,
      locked: locked && d.openAt[i] > fr,
      flash: locked && fr - d.openAt[i] >= 0 && fr - d.openAt[i] < 3,
      busy: busy.has(i), stuck: stuckOn.has(i), target: target.has(i),
    }
  })
  return { cells, agents }
}

/** Small key under a map: a glyph and a few words each. */
export function Legend({ items, style }: { items: { g: ReactNode; t: string }[]; style?: CSSProperties }) {
  return (
    <div className="legend" style={style}>
      {items.map((it) => (
        <span key={it.t}><svg width={30} height={30} viewBox="-15 -15 30 30" aria-hidden style={{ overflow: 'visible' }}>{it.g}</svg>{it.t}</span>
      ))}
    </div>
  )
}

export const KEY = {
  agent: (tone: Tone = 'neutral') => ({ g: <Robot y={13} s={0.6} color={TONE[tone]} />, t: 'an agent' }),
  value: { g: <Box x={-12} y={-12} s={24} level={0.55} />, t: 'a service: green is value left' },
  stuck: { g: <Robot y={13} s={0.6} mood="stuck" z={false} />, t: 'stuck: getting nothing' },
  moving: (tone: Tone = 'neutral') => ({
    g: <path d="M -13 6 Q 0 -14 13 6" fill="none" stroke={TONE[tone]} strokeWidth={2.5} strokeDasharray="2 6" strokeLinecap="round" />,
    t: 'moving to another service',
  }),
  locked: { g: <Box x={-12} y={-12} s={24} level={0} locked />, t: 'locked until it opens' },
}

/** Seconds since the component started (or since `key` changed), looping every `period`. */
export function useLoop(period: number, key: unknown = 0, on = true): number {
  const [t, setT] = useState(0)
  useEffect(() => {
    setT(0)
    if (!on) return
    let raf = 0
    const t0 = performance.now()
    // a frame's timestamp can be earlier than t0: never let time go negative
    const tick = (now: number) => { setT((Math.max(0, now - t0) / 1000) % period); raf = requestAnimationFrame(tick) }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [period, key, on])
  return t
}

/** Seconds since mount, counting up to `max` and then holding. */
export function useElapsed(max: number): number {
  const [t, setT] = useState(0)
  useEffect(() => {
    let raf = 0
    const t0 = performance.now()
    const tick = (now: number) => {
      const e = Math.max(0, now - t0) / 1000
      setT(Math.min(max, e))
      if (e < max) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [max])
  return t
}

/** A point on a quadratic arc from a to b that bends up by `lift`. */
export function arc(a: { x: number; y: number }, b: { x: number; y: number }, u: number, lift: number) {
  const cx = (a.x + b.x) / 2
  const cy = Math.min(a.y, b.y) - lift
  const v = 1 - u
  return { x: v * v * a.x + 2 * v * u * cx + u * u * b.x, y: v * v * a.y + 2 * v * u * cy + u * u * b.y, cx, cy }
}
