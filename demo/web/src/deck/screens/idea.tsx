// Chapter 2: the idea. A bee leaves a flower when it gives less than the average elsewhere;
// Forager's agents do the same, each watching what its own service gives against the team's average.
import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'
import { arc, Box, Robot, useLoop } from '../net'
import { Sparks } from '../scenes'
import { Frame, type ScreenProps } from '../ui'

// nectar per second on one flower, falling as it runs dry; the dashed line is the average elsewhere
const AVG = 0.32
const rate = (t: number) => Math.exp(-t / 1.4)
const LEAVE = -1.4 * Math.log(AVG)
const PACE = 0.85                     // model time per second of animation
const FLY = 1.6                       // seconds in the air

function Flower({ x, y, r, nectar, faded }: { x: number; y: number; r: number; nectar: number; faded?: boolean }) {
  return (
    <g opacity={faded ? 0.42 : 1}>
      <path d={`M ${x} ${y + r * 0.4} C ${x - r * 0.3} ${y + r * 1.6}, ${x + r * 0.3} ${y + r * 2.4}, ${x} ${GROUND}`} stroke="#4f8a68" strokeWidth={Math.max(3, r * 0.11)} fill="none" />
      <ellipse cx={x + r * 0.55} cy={y + r * 1.9} rx={r * 0.42} ry={r * 0.16} fill="#4f8a68" transform={`rotate(-25 ${x + r * 0.55} ${y + r * 1.9})`} />
      {Array.from({ length: 6 }, (_, i) => {
        const a = (i * 60 * Math.PI) / 180
        return <ellipse key={i} cx={x + Math.cos(a) * r * 0.62} cy={y + Math.sin(a) * r * 0.62} rx={r * 0.5} ry={r * 0.3}
          fill="#efe4cf" opacity={0.92} transform={`rotate(${i * 60} ${x + Math.cos(a) * r * 0.62} ${y + Math.sin(a) * r * 0.62})`} />
      })}
      <circle cx={x} cy={y} r={r * 0.44} fill="var(--panel)" stroke="#d8cbb0" strokeWidth={2} />
      <circle cx={x} cy={y} r={Math.max(0, r * 0.4 * Math.sqrt(Math.max(0, nectar)))} fill="var(--nectar)" />
    </g>
  )
}

function BeeGlyph({ x, y, tilt = 0 }: { x: number; y: number; tilt?: number }) {
  return (
    <g transform={`translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${tilt}) scale(1.45)`}>
      <ellipse className="wing" cx={-3} cy={-17} rx={9} ry={13} />
      <ellipse className="wing" cx={7} cy={-15} rx={8} ry={11} />
      <path d="M -19 0 l -8 2 l 8 3 z" fill="#2a1d05" />
      <ellipse cx={0} cy={0} rx={19} ry={13} fill="var(--forager)" />
      <line x1={-6} x2={-6} y1={-12} y2={12} stroke="#2a1d05" strokeWidth={4.5} />
      <line x1={3} x2={3} y1={-12.5} y2={12.5} stroke="#2a1d05" strokeWidth={4.5} />
      <circle cx={18} cy={-2} r={8.5} fill="#2a1d05" />
      <circle cx={21} cy={-4} r={2.4} fill="var(--ink)" />
    </g>
  )
}

const GROUND = 430

export function Bee({ build }: ScreenProps) {
  const rule = build >= 1
  const period = rule ? 7.6 : 7.2
  const time = useLoop(period, build)
  const tm = Math.min(rule ? LEAVE : 4, time * PACE)
  const leftAt = LEAVE / PACE
  const flying = rule && time >= leftAt && time < leftAt + FLY
  const landed = rule && time >= leftAt + FLY
  const A = { x: 140, y: 250, r: 62 }
  const B = { x: 470, y: 230, r: 62 }
  const onA = { x: A.x - 10, y: A.y - A.r * 0.44 - 12 }
  const onB = { x: B.x - 10, y: B.y - B.r * 0.44 - 12 }
  const bob = Math.sin(time * 9) * 2.5
  const fly = arc(onA, onB, flying ? (time - leftAt) / FLY : landed ? 1 : 0, 110)
  const bee = flying ? fly : landed ? { x: onB.x, y: onB.y + bob } : { x: onA.x, y: onA.y + bob }
  const nectarA = rate(tm)
  const nectarB = landed ? 1 - 0.12 * (time - leftAt - FLY) : 1
  const drinking = !flying && (landed || rate(tm) > 0.06)

  // the chart: nectar per second on this flower, against time on it
  const X0 = 700
  const PX = 172
  const Y0 = 400
  const PY = 300
  const x = (t: number) => X0 + t * PX
  const y = (v: number) => Y0 - v * PY
  const curve = (a: number, b: number) => Array.from({ length: 61 }, (_, i) => a + ((b - a) * i) / 60).map((t) => `${x(t).toFixed(1)},${y(rate(t)).toFixed(1)}`).join(' ')
  return (
    <Frame head={rule ? 'A bee leaves when its flower gives less than average.' : 'Bees solved this long ago.'}
      support={rule ? 'Biologists call this the marginal value theorem.' : 'A bee drinks from a flower, but the nectar slowly runs low.'}>
      <svg width={1408} height={470} viewBox="0 0 1408 470" aria-hidden style={{ overflow: 'visible' }}>
        {/* the scene */}
        <line x1={10} x2={600} y1={GROUND} y2={GROUND} stroke="var(--line-2)" strokeWidth={2} />
        <Flower x={300} y={300} r={34} nectar={0.8} faded />
        <Flower x={570} y={330} r={28} nectar={0.7} faded />
        <Flower x={A.x} y={A.y} r={A.r} nectar={nectarA} />
        <Flower x={B.x} y={B.y} r={B.r} nectar={nectarB} faded={!rule} />
        <text x={A.x} y={GROUND + 32} textAnchor="middle" className="scene-l">this flower</text>
        <text x={430} y={GROUND + 32} textAnchor="middle" className="scene-l" style={{ fill: 'var(--ink-3)' }}>other flowers</text>
        {drinking && <Sparks x={landed ? B.x : A.x} y={(landed ? B.y : A.y) - 14} t={time} on n={2} />}
        {flying && <path d={`M ${onA.x} ${onA.y} Q ${fly.cx} ${fly.cy} ${onB.x} ${onB.y}`} fill="none" stroke="var(--forager)" strokeWidth={2.5} strokeDasharray="2 7" strokeLinecap="round" />}
        <BeeGlyph x={bee.x} y={bee.y} tilt={flying ? -14 : 0} />

        {/* the chart */}
        <line className="axis" x1={X0} y1={y(0)} x2={x(4)} y2={y(0)} />
        <line className="axis" x1={X0} y1={y(0)} x2={X0} y2={y(1.08)} />
        <text className="ax-l" x={X0 + 14} y={y(1.08) + 6}>nectar per second, on this flower</text>
        <text className="ax-l" x={x(4)} y={y(0) + 34} textAnchor="end">time on this flower →</text>
        {rule && <polyline points={curve(LEAVE, 4)} fill="none" stroke="var(--nectar)" strokeWidth={3} strokeDasharray="3 8" opacity={0.45} />}
        <polyline points={curve(0, Math.max(0.001, tm))} fill="none" stroke="var(--nectar)" strokeWidth={5} strokeLinejoin="round" />
        {rule && (
          <g>
            <line x1={X0} x2={x(4)} y1={y(AVG)} y2={y(AVG)} stroke="var(--forager)" strokeWidth={3} strokeDasharray="10 8" />
            <text x={x(4)} y={y(AVG) - 14} textAnchor="end" className="ax-l" style={{ fill: 'var(--forager)' }}>average of other flowers</text>
          </g>
        )}
        <circle cx={x(tm)} cy={y(rate(tm))} r={rule && tm >= LEAVE - 1e-6 ? 13 : 8} fill={rule && tm >= LEAVE - 1e-6 ? 'var(--forager)' : 'var(--ink)'} />
        {rule && tm >= LEAVE - 1e-6 && (
          <g>
            <line x1={x(LEAVE)} x2={x(LEAVE)} y1={y(0)} y2={y(AVG)} stroke="var(--forager)" strokeWidth={2} />
            <text x={x(LEAVE) + 14} y={y(0) - 14} className="ax-l" style={{ fill: 'var(--ink)', fontWeight: 700, fontSize: 22 }}>leave here</text>
          </g>
        )}
      </svg>
    </Frame>
  )
}

// ---- the rule for a team: each agent watches what it gets against the team's average ----------
const LANES = 4
const R_LINE = 0.32
const TICK = 110
const WALK = 14                        // ticks to walk to the next service
const DRY_WAIT = 14                    // without the rule: ticks spent on a dry service before leaving

interface Lane { r0: number; tau: number; t: number; r: number; svc: number; phase: 'work' | 'dry' | 'leave'; k: number; from: number }

function rng(seed: number) {
  let s = seed >>> 0
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296)
}

export function Rule({ build }: ScreenProps) {
  const rand = useRef(rng(11))
  const rule = build >= 1
  const fresh = (svc: number): Lane => {
    const r0 = 0.55 + rand.current() * 0.45
    return { r0, tau: 9 + rand.current() * 30, t: 0, r: r0, svc, phase: 'work', k: 0, from: 1 }
  }
  const [lanes, setLanes] = useState<Lane[]>(() => Array.from({ length: LANES }, (_, i) => {
    const l = fresh(i * 100)
    const t = Math.floor(rand.current() * 10)
    return { ...l, t, r: l.r0 * Math.exp(-t / l.tau) }
  }))
  useEffect(() => {
    const id = window.setInterval(() => {
      setLanes((ls) => ls.map((l) => {
        if (l.phase === 'leave') return l.k + 1 >= WALK ? fresh(l.svc + 1) : { ...l, k: l.k + 1 }
        if (l.phase === 'dry') return l.k + 1 >= DRY_WAIT ? { ...l, phase: 'leave', k: 0 } : { ...l, k: l.k + 1, r: 0.02 }
        const t = l.t + 1
        const r = l.r0 * Math.exp(-t / l.tau) * (0.95 + rand.current() * 0.1)
        if (rule && t > 3 && r < R_LINE) return { ...l, t, r, phase: 'leave', k: 0, from: Math.exp(-t / l.tau) }
        if (!rule && r < 0.05) return { ...l, t, r, phase: 'dry', k: 0 }
        return { ...l, t, r }
      }))
    }, TICK)
    return () => clearInterval(id)
  }, [rule]) // eslint-disable-line react-hooks/exhaustive-deps

  const color = rule ? 'var(--forager)' : 'var(--ink)'
  const S = 100
  const BY = 66
  const MT = 214
  const MH = 186
  const line = MT + MH - 5 - R_LINE * (MH - 10)
  const cxs = Array.from({ length: LANES }, (_, i) => 120 + i * 270)
  return (
    <Frame head={rule ? 'Below the team’s average, it moves on.' : 'Forager gives every agent the same rule.'}
      support={rule ? 'No time limit to tune. Rich services keep their agent longer.' : 'Each agent watches what it gets right now. With no rule, it waits until it is dry.'}>
      <svg width={1300} height={480} viewBox="0 0 1300 480" aria-hidden style={{ overflow: 'visible' }}>
        {lanes.map((l, i) => {
          const cx = cxs[i]
          const level = l.phase === 'leave' ? (rule ? l.from : 0) : Math.exp(-l.t / l.tau)
          const home = { x: cx, y: BY - 1 }
          const away = { x: cx + 130, y: BY - 20 }
          const w = l.phase === 'leave' ? (l.k + 1) / WALK : 0
          const p = arc(home, away, w, 60)
          const dry = l.phase === 'dry'
          const low = dry || (l.phase === 'leave' && rule) || (rule && l.r < R_LINE)
          const barH = Math.min(1.05, l.r) * (MH - 10)
          return (
            <g key={i}>
              <AnimatePresence initial={false}>
                <motion.g key={l.svc} initial={{ opacity: 0, x: 50 }} animate={{ opacity: l.phase === 'leave' ? 0.35 : 1, x: 0 }}
                  exit={{ opacity: 0, x: -40 }} transition={{ duration: 0.35 }}>
                  <Box x={cx - S / 2} y={BY} s={S} level={level} lin busy stuck={dry} />
                </motion.g>
              </AnimatePresence>
              <Sparks x={cx} y={BY + 2} t={(l.t * TICK) / 1000} on={l.phase === 'work' && l.r > 0.06} />
              {l.phase === 'leave' && (
                <path d={`M ${p.x} ${p.y} Q ${(1 - w) * p.cx + w * away.x} ${(1 - w) * p.cy + w * away.y} ${away.x} ${away.y}`}
                  fill="none" stroke={color} strokeWidth={2.5} strokeDasharray="2 7" strokeLinecap="round" />
              )}
              <g opacity={l.phase === 'leave' ? 1 - Math.max(0, w - 0.6) / 0.4 : 1}>
                <Robot x={p.x} y={p.y} s={1.12} color={color} mood={l.phase === 'leave' ? 'walk' : dry ? 'stuck' : 'ok'} />
              </g>
              {/* what it gets right now */}
              <rect x={cx - 32} y={MT} width={64} height={MH} rx={10} fill="var(--panel)" stroke="var(--line)" strokeWidth={1.5} />
              <rect x={cx - 25} y={MT + MH - 5 - barH} width={50} height={barH} rx={6}
                fill={low ? 'var(--stuck)' : 'var(--nectar)'} style={{ transition: 'height 0.1s linear, y 0.1s linear' }} />
              <text x={cx} y={MT + MH + 28} textAnchor="middle" className="scene-l">Agent {i + 1}</text>
              <text x={cx} y={MT + MH + 56} textAnchor="middle" style={{ fontSize: 18, fontWeight: 700, fill: l.phase === 'leave' ? color : dry ? 'var(--stuck)' : 'var(--ink-3)' }}>
                {l.phase === 'leave' ? (rule ? 'below average: moves on' : 'finally moves on') : dry ? 'dry, still waiting' : 'collecting'}
              </text>
            </g>
          )
        })}
        <text x={cxs[0] - 48} y={MT + 16} className="scene-l" textAnchor="end">getting</text>
        <text x={cxs[0] - 48} y={MT + 38} className="scene-l" textAnchor="end">now</text>
        {rule && (
          <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.5 }}>
            <line x1={cxs[0] - 60} x2={cxs[LANES - 1] + 60} y1={line} y2={line} stroke="var(--forager)" strokeWidth={3} strokeDasharray="10 7" />
            <text x={cxs[LANES - 1] + 74} y={line - 4} className="ax-l" style={{ fill: 'var(--forager)', fontWeight: 700 }}>team’s average,</text>
            <text x={cxs[LANES - 1] + 74} y={line + 20} className="ax-l" style={{ fill: 'var(--forager)' }}>measured as they work</text>
          </motion.g>
        )}
      </svg>
    </Frame>
  )
}
