// Results: uneven networks, both kinds of service, and real AI agents.
import { motion } from 'framer-motion'
import { useResults } from '../../lib/api'
import type { RobustRow, SweepPoint } from '../../lib/types'
import { Robot } from '../net'
import { Big, Count, Frame, Reveal, drawIn, toPath, type ScreenProps } from '../ui'

export function Sweep(_: ScreenProps) {
  const { data: res } = useResults()
  const W = 900
  const H = 400
  const PL = 70
  const lo = -32
  const hi = 18
  const x = (s: number) => PL + (s / 1.2) * (W - PL - 30)
  const y = (v: number) => 20 + ((hi - v) / (hi - lo)) * (H - 60)
  const line = (ps: SweepPoint[]) => ps.map((p) => `${x(p.sigma).toFixed(1)},${y(p.pct).toFixed(1)}`).join(' ')
  const band = (ps: SweepPoint[]) => [...ps.map((p) => `${x(p.sigma)},${y(p.hi)}`), ...[...ps].reverse().map((p) => `${x(p.sigma)},${y(p.lo)}`)].join(' ')
  const g = res?.sweep.guarded
  const top = g?.find((p) => p.sigma === 1.2)
  return (
    <Frame head="The more uneven the network, the more Forager saves." support="On even networks, a well-tuned time limit still wins.">
      <div className="row" style={{ alignItems: 'flex-start', gap: 60 }}>
        <svg width={W} height={H + 20} viewBox={`0 0 ${W} ${H + 20}`} aria-hidden style={{ overflow: 'visible' }}>
          {[-30, -15, 15].map((v) => (
            <g key={v}><line className="grid" x1={PL} x2={W - 30} y1={y(v)} y2={y(v)} /><text className="tick-l" x={PL - 12} y={y(v) + 5} textAnchor="end">{v > 0 ? '+' : ''}{v}%</text></g>
          ))}
          <text className="ax-l" x={x(0)} y={H - 6} textAnchor="middle">even</text>
          <text className="ax-l" x={x(1.2)} y={H - 6} textAnchor="middle">very uneven</text>
          <line className="zero" x1={PL} x2={W - 30} y1={y(0)} y2={y(0)} />
          <text x={PL + 8} y={y(0) - 12} className="ax-l" style={{ fill: 'var(--timeout)' }}>best time limit</text>
          <text x={W - 30} y={y(hi) + 6} textAnchor="end" className="tick-l">faster ↑</text>
          {g && (
            <g>
              <motion.polygon points={band(g)} fill="var(--forager)" initial={{ opacity: 0 }} animate={{ opacity: 0.14 }} transition={{ delay: 0.9 }} />
              <motion.path d={toPath(line(g))} fill="none" stroke="var(--forager)" strokeWidth={5} {...drawIn(1.4, 0.2)} />
              {g.map((p, i) => <motion.circle key={p.sigma} cx={x(p.sigma)} cy={y(p.pct)} r={7} fill="var(--forager)" initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: 0.3 + i * 0.25 }} />)}
              <text x={x(1.2) + 14} y={y(g[4].pct) + 6} className="ax-l" style={{ fill: 'var(--forager)', fontWeight: 700 }}>Forager</text>
            </g>
          )}
        </svg>
        <div style={{ paddingTop: 20, width: 330 }}>
          {top && <Big tone="forager" label="faster on the most uneven networks">+<Count to={top.pct} />%</Big>}
          <p className="f-note" style={{ marginTop: 30 }}>Simulator, 30 runs per point. Shaded: 95% range.</p>
        </div>
      </div>
    </Frame>
  )
}

function Bar({ c, max, tone, show }: { c: RobustRow['dim']; max: number; tone: string; show: boolean }) {
  if (c.solve === 0) {
    return (
      <span className="row stuck-ink" style={{ fontWeight: 700, fontSize: 20, gap: 10 }}>
        <svg width={26} height={30} viewBox="-13 -26 26 30" aria-hidden style={{ overflow: 'visible' }}><Robot s={0.6} mood="stuck" z={false} /></svg>
        stuck, never finishes
      </span>
    )
  }
  const w = (380 * (c.ticks || 0)) / max
  return (
    <div className="row" style={{ gap: 14 }}>
      <motion.div style={{ height: 26, borderRadius: 7, background: tone }} initial={{ width: 0 }} animate={{ width: show ? w : 0 }} transition={{ duration: 0.8 }} />
      <span className="mono" style={{ fontSize: 18 }}>{c.ticks?.toFixed(0)}</span>
    </div>
  )
}

export function Both({ build }: ScreenProps) {
  const { data: res } = useResults()
  const rows = res?.robust.policies ?? []
  const label: Record<string, string> = { t60: 'Time limit, 60 steps', t8: 'Time limit, 8 steps', mvt: 'Simple rule', guarded: 'Forager' }
  const tone: Record<string, string> = { t60: 'var(--timeout)', t8: 'var(--timeout)', mvt: 'var(--plain)', guarded: 'var(--forager)' }
  const show = ['t60', 't8', 'mvt', 'guarded']
  const max = Math.max(...rows.filter((r) => show.includes(r.key)).map((r) => Math.max(r.dim.ticks || 0, r.con.ticks || 0)), 1)
  return (
    <Frame head={build === 0 ? 'Every other option is slow or stuck on one kind.' : 'Only Forager does well on both.'}
      support={build === 0 ? 'Steps to finish the job. Shorter is better.' : 'Never stuck, and the fastest on slow-payout services.'}>
      <div style={{ display: 'grid', gridTemplateColumns: '320px 540px 540px', rowGap: 26, alignItems: 'center' }}>
        <span />
        <span style={{ fontSize: 20, color: 'var(--ink-2)' }}>Pays out slowly</span>
        <span style={{ fontSize: 20, color: 'var(--ink-2)' }}>Locked until it opens</span>
        {show.map((k) => {
          const r = rows.find((x) => x.key === k)
          if (!r) return null
          const on = k !== 'guarded' || build >= 1
          return [
            <Reveal key={`${k}l`} on={on}>
              <span className="row" style={{ gap: 12, fontSize: 22, fontWeight: k === 'guarded' ? 700 : 500, color: k === 'guarded' ? 'var(--forager)' : 'var(--ink)' }}>
                <svg width={22} height={28} viewBox="-13 -30 26 34" aria-hidden><Robot s={0.66} color={tone[k]} /></svg>
                {label[k]}
              </span>
            </Reveal>,
            <Reveal key={`${k}d`} on={on}><Bar c={r.dim} max={max} tone={tone[k]} show={on} /></Reveal>,
            <Reveal key={`${k}c`} on={on}><Bar c={r.con} max={max} tone={tone[k]} show={on} /></Reveal>,
          ]
        })}
      </div>
    </Frame>
  )
}

export function Llm({ build }: ScreenProps) {
  const { data: res } = useResults()
  const rows = res?.llm ?? []
  return (
    <Frame head={build === 0 ? 'It also works with real AI agents.' : 'Forager finished every run, with every model.'}
      support={build === 0 ? 'Five open AI models chose every action. Runs finished on locked services:' : 'The simple rule finished none.'}>
      <div style={{ display: 'grid', gridTemplateColumns: '300px 260px 260px', rowGap: 20, alignItems: 'center' }}>
        <span />
        <span style={{ fontSize: 20, color: 'var(--plain)' }}>Simple rule</span>
        <Reveal on={build >= 1}><span style={{ fontSize: 20, color: 'var(--forager)', fontWeight: 700 }}>Forager</span></Reveal>
        {rows.map((m) => [
          <span key={`${m.key}n`} style={{ fontSize: 24 }}>{m.label}</span>,
          <span key={`${m.key}a`} className="mono stuck-ink" style={{ fontSize: 30 }}>{Math.round(100 * m.con.mvt_solve)}%</span>,
          <Reveal key={`${m.key}b`} on={build >= 1}><span className="mono forager-ink" style={{ fontSize: 30, fontWeight: 700 }}>{Math.round(100 * m.con.guarded_solve)}%</span></Reveal>,
        ])}
      </div>
    </Frame>
  )
}
