// Small looping scenes, one robot on one service, that act out each idea: a fixed time limit
// leaving too early or too late, the two kinds of service, and Forager's two ways to leave.
import { arc, Box, Robot, useLoop } from './net'

/** Value rising from a box into the robot above it while it collects. */
export function Sparks({ x, y, t, on, n = 3 }: { x: number; y: number; t: number; on: boolean; n?: number }) {
  if (!on) return null
  return (
    <g>
      {Array.from({ length: n }, (_, i) => {
        const u = (t * 1.8 + i / n) % 1
        return <circle key={i} cx={x + (i - (n - 1) / 2) * 9} cy={y - u * 22} r={3.2 - u * 1.4} fill="#b4f2cf" opacity={1 - u} />
      })}
    </g>
  )
}

/** A countdown ring for a fixed time limit. */
function Timer({ x, y, r, left, total }: { x: number; y: number; r: number; left: number; total: number }) {
  const C = 2 * Math.PI * r
  const done = left <= 0
  return (
    <g transform={`translate(${x} ${y})`}>
      <circle r={r} fill="none" stroke="var(--line-2)" strokeWidth={9} />
      <circle r={r} fill="none" stroke="var(--timeout)" strokeWidth={9} strokeLinecap="round"
        strokeDasharray={`${(C * left) / total} ${C}`} transform="rotate(-90)" />
      <text y={12} textAnchor="middle" style={{ fill: done ? 'var(--timeout)' : 'var(--ink)', fontFamily: 'var(--serif)', fontWeight: 600, fontSize: 40 }}>
        {Math.max(0, Math.ceil(left))}
      </text>
      <text y={r + 30} textAnchor="middle" className="scene-l" style={{ fill: 'var(--timeout)' }}>{done ? 'time is up: leave' : 'steps left'}</text>
    </g>
  )
}

const STEP = 0.38
const LIMIT = 12

/** One robot under a fixed limit of 12 steps, on a rich service or on a poor one. */
export function LimitScene({ rich }: { rich: boolean }) {
  const t = useLoop(9.4)
  const step = t / STEP
  const k = Math.min(step, LIMIT)
  const level = rich ? Math.exp(-k / 22) : Math.max(0, 1 - k / 4) ** 1.4
  const gaining = rich ? step < LIMIT : step < 4
  const dry = !rich && step >= 4 && step < LIMIT
  const leaving = step >= LIMIT
  const w = Math.min(1, (t - LIMIT * STEP) / 1.5)
  const B = { x: 40, y: 80, s: 140 }
  const home = { x: B.x + B.s / 2, y: B.y - 1 }
  const away = { x: 540, y: B.y - 10 }
  const p = arc(home, away, leaving ? w : 0, 120)
  const left = Math.round(100 * Math.exp(-LIMIT / 22))
  return (
    <svg width={560} height={300} viewBox="0 0 560 300" aria-hidden style={{ overflow: 'visible' }}>
      <Box x={B.x} y={B.y} s={B.s} level={level} lin stuck={dry} busy />
      <Sparks x={home.x} y={home.y + 2} t={t} on={gaining} />
      {leaving && <path d={`M ${home.x} ${home.y} Q ${p.cx} ${p.cy} ${away.x} ${away.y}`} fill="none" stroke="var(--timeout)" strokeWidth={2.5} strokeDasharray="2 7" strokeLinecap="round" />}
      <g opacity={leaving ? 1 - Math.max(0, w - 0.7) / 0.3 : 1}>
        <Robot x={p.x} y={p.y} s={1.25} color="var(--timeout)" mood={leaving ? 'walk' : dry ? 'stuck' : 'ok'} />
      </g>
      <Timer x={380} y={140} r={56} left={LIMIT - k} total={LIMIT} />
      {leaving && (
        <text x={B.x} y={B.y + B.s + 52} className="tag-bad">
          {rich ? `Left too early: ${left}% still here` : `Stayed too long: ${LIMIT - 4} steps of nothing`}
        </text>
      )}
    </svg>
  )
}

/** A service of each kind, worked by one robot, with what it has collected so far drawn beside it. */
export function KindScene({ kind, w = 540 }: { kind: 'gradual' | 'locked'; w?: number }) {
  const t = useLoop(6.4)
  const u = Math.min(1, t / 4.6)
  const OPEN = 0.62
  const got = kind === 'gradual' ? (1 - Math.exp(-4 * u)) / (1 - Math.exp(-4)) : u < OPEN ? 0 : Math.min(1, (u - OPEN) / 0.05)
  const locked = kind === 'locked' && u < OPEN
  const B = { x: 10, y: 66, s: 112 }
  const top = { x: B.x + B.s / 2, y: B.y - 1 }
  const gaining = kind === 'gradual' ? u < 0.95 : u >= OPEN && u < OPEN + 0.08
  const tries = kind === 'locked' ? Math.floor(Math.min(u, OPEN) / 0.07) : 0
  // the curve: collected so far against time spent
  const CX = 180
  const CW = 290
  const CY = 40
  const CH = 130
  const f = (x: number) => (kind === 'gradual' ? (1 - Math.exp(-4 * x)) / (1 - Math.exp(-4)) : x < OPEN ? 0 : 1)
  const pts = Array.from({ length: 61 }, (_, i) => i / 60).filter((x) => x <= u + 1e-9)
    .map((x) => `${(CX + x * CW).toFixed(1)},${(CY + CH - f(x) * CH).toFixed(1)}`).join(' ')
  return (
    <svg width={w} height={(w * 210) / 480} viewBox="0 0 480 210" aria-hidden style={{ overflow: 'visible' }}>
      <Box x={B.x} y={B.y} s={B.s} level={1 - got} lin locked={locked} flash={kind === 'locked' && u >= OPEN && u < OPEN + 0.1} busy />
      <Sparks x={top.x} y={top.y + 2} t={t} on={gaining} n={kind === 'locked' ? 5 : 3} />
      <Robot x={top.x} y={top.y} s={1.05} color="var(--ink)" />
      {kind === 'locked' && u < OPEN && tries > 0 && (
        <text x={top.x + 24} y={top.y - 36} style={{ fill: 'var(--stuck)', fontWeight: 800, fontSize: 18 }}>✗ try {tries}</text>
      )}
      {kind === 'locked' && u >= OPEN && (
        <text x={top.x + 24} y={top.y - 36} style={{ fill: 'var(--nectar)', fontWeight: 800, fontSize: 18 }}>✓ open</text>
      )}
      <line className="axis" x1={CX} y1={CY + CH} x2={CX + CW} y2={CY + CH} />
      <line className="axis" x1={CX} y1={CY + CH} x2={CX} y2={CY - 6} />
      <text x={CX + 8} y={CY + 4} className="tick-l">collected</text>
      <text x={CX + CW} y={CY + CH + 24} textAnchor="end" className="tick-l">time spent →</text>
      {pts && <polyline points={pts} fill="none" stroke="var(--nectar)" strokeWidth={4} strokeLinejoin="round" />}
      <circle cx={CX + u * CW} cy={CY + CH - f(u) * CH} r={6} fill="var(--ink)" />
    </svg>
  )
}

/** Forager's exits. 1: it paid, then fell below the team's average. 2: nothing for 16 steps. */
export function ExitScene({ exit, width = 540 }: { exit: 1 | 2; width?: number }) {
  const t = useLoop(8)
  const B = { x: 10, y: 96, s: 104 }
  const N = { x: 360, y: 96, s: 104 }
  const home = { x: B.x + B.s / 2, y: B.y - 1 }
  const next = { x: N.x + N.s / 2, y: N.y - 1 }
  // exit 1: rate rises, peaks, decays; the robot leaves where it crosses the average
  const AVG = 0.34
  const rate = (x: number) => (x < 0.12 ? x / 0.12 : Math.exp(-(x - 0.12) * 3.4))
  const CROSS = 0.12 + Math.log(1 / AVG) / 3.4
  const u = Math.min(1, t / 4.4)
  const leaveAt = exit === 1 ? CROSS * 4.4 : 16 * 0.19
  const leaving = t >= leaveAt
  const w = Math.min(1, (t - leaveAt) / 1.5)
  const p = arc(home, next, leaving ? w : 0, 46)
  const arrived = leaving && w >= 1
  const r = exit === 1 ? rate(Math.min(u, CROSS)) : 0
  const level = exit === 1 ? Math.max(0, 1 - Math.min(u, CROSS) * 1.35) : 1
  const idle = exit === 2 ? Math.min(16, Math.floor(t / 0.19)) : 0
  // meter
  const MX = 168
  const MY = 62
  const MW = 56
  const MH = 150
  return (
    <svg width={width} height={(width * 250) / 480} viewBox="0 0 480 250" aria-hidden style={{ overflow: 'visible' }}>
      <Box x={B.x} y={B.y} s={B.s} level={level} lin locked={exit === 2} busy={!leaving} />
      <Box x={N.x} y={N.y} s={N.s} level={0.9} lin target={leaving && !arrived} color="var(--forager)" busy={arrived} />
      {exit === 1 && (
        <g>
          <rect x={MX} y={MY} width={MW} height={MH} rx={8} fill="var(--panel-2)" />
          <rect x={MX + 6} y={MY + MH - r * (MH - 6) - 3} width={MW - 12} height={r * (MH - 6)} rx={5}
            fill={r <= AVG + 1e-6 && t > 0.6 ? 'var(--stuck)' : 'var(--nectar)'} />
          <line x1={MX - 14} x2={MX + MW + 14} y1={MY + MH - AVG * (MH - 6) - 3} y2={MY + MH - AVG * (MH - 6) - 3}
            stroke="var(--forager)" strokeWidth={3} strokeDasharray="8 6" />
          <text x={MX + MW / 2} y={MY + MH + 26} textAnchor="middle" className="tick-l">getting now</text>
          <text x={MX + MW + 20} y={MY + MH - AVG * (MH - 6) + 3} className="tick-l" style={{ fill: 'var(--forager)' }}>avg</text>
        </g>
      )}
      {exit === 2 && (
        <g>
          {Array.from({ length: 16 }, (_, i) => (
            <rect key={i} x={150 + (i % 8) * 23} y={108 + Math.floor(i / 8) * 26} width={17} height={19} rx={4}
              fill={i < idle ? 'var(--stuck)' : 'var(--panel-2)'} stroke="var(--line-2)" strokeWidth={1} />
          ))}
          <text x={150} y={182} className="tick-l">{idle} of 16 steps</text>
          <text x={150} y={202} className="tick-l">with nothing</text>
        </g>
      )}
      <Sparks x={home.x} y={home.y + 2} t={t} on={exit === 1 && !leaving && t > 0.1} />
      <Sparks x={next.x} y={next.y + 2} t={t} on={arrived} />
      {leaving && <path d={`M ${home.x} ${home.y} Q ${p.cx} ${p.cy} ${next.x} ${next.y}`} fill="none" stroke="var(--forager)" strokeWidth={2.5} strokeDasharray="2 7" strokeLinecap="round" />}
      <Robot x={p.x} y={p.y} s={1.05} color="var(--forager)" mood={leaving && !arrived ? 'walk' : 'ok'} />
      {leaving && (
        <text x={home.x} y={B.y + B.s + 30} textAnchor="middle"
          style={{ fill: 'var(--forager)', fontWeight: 800, fontSize: 19, letterSpacing: '0.04em' }}>EXIT {exit} →</text>
      )}
    </svg>
  )
}
