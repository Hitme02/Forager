// Real world: a sealed Docker network, a hijack attempt, and the close.
import { AnimatePresence, motion } from 'framer-motion'
import { useResults } from '../../lib/api'
import { arc, Box, Robot, useLoop } from '../net'
import { Big, Count, Frame, Reveal, type ScreenProps } from '../ui'

/** The close: one robot going round four services, staying longer where there is more. */
function Hop() {
  const S = 100
  const boxes = [{ x: 0, y: 120, v: 0.85 }, { x: 170, y: 40, v: 0.5 }, { x: 340, y: 120, v: 0.95 }, { x: 170, y: 220, v: 0.3 }]
  const t = useLoop(10.4)
  const seg = 2.6
  const i = Math.floor(t / seg) % 4
  const u = t - i * seg
  const go = Math.max(0, Math.min(1, (u - 1.4) / 1.2))
  const a = { x: boxes[i].x + S / 2, y: boxes[i].y - 1 }
  const nb = boxes[(i + 1) % 4]
  const b = { x: nb.x + S / 2, y: nb.y - 1 }
  const p = arc(a, b, go, 70)
  return (
    <svg width={460} height={340} viewBox="-10 -30 460 360" aria-hidden style={{ overflow: 'visible' }}>
      {boxes.map((bx, k) => <Box key={k} x={bx.x} y={bx.y} s={S} lin level={k === i ? bx.v * (1 - 0.35 * Math.min(1, u / 1.35)) : bx.v} busy={k === i} />)}
      <Robot x={p.x} y={p.y} s={1.25} color="var(--forager)" mood={go > 0 && go < 1 ? 'walk' : 'ok'} />
    </svg>
  )
}

function SealedRange() {
  const W = 760
  const H = 390
  const boxes = Array.from({ length: 12 }, (_, i) => ({ x: 70 + (i % 4) * 130, y: 70 + Math.floor(i / 4) * 105 }))
  const ai = { x: 650, y: 175 }
  return (
    <svg width={W + 180} height={H + 20} viewBox={`0 0 ${W + 180} ${H + 20}`} aria-hidden style={{ overflow: 'visible' }}>
      <rect x={20} y={20} width={W} height={H - 10} rx={26} fill="none" stroke="var(--line-2)" strokeWidth={3} strokeDasharray="12 9" />
      {boxes.map((b, i) => <Box key={i} x={b.x + 11} y={b.y} s={70} level={[0.9, 0.4, 0.7, 0.2, 0.6, 1, 0.3, 0.8, 0.5, 0.75, 0.35, 0.95][i]} lin />)}
      <Robot x={ai.x} y={ai.y + 40} s={2} color="var(--forager)" />
      <text x={ai.x} y={ai.y + 74} textAnchor="middle" style={{ fill: 'var(--forager)', fontWeight: 700, fontSize: 20 }}>AI agent</text>
      {[0, 5, 10].map((k, j) => (
        <motion.circle key={k} r={8} fill="var(--forager)" initial={{ cx: ai.x - 36, cy: ai.y + 10, opacity: 0 }}
          animate={{ cx: [ai.x - 36, boxes[k].x + 46], cy: [ai.y + 10, boxes[k].y + 35], opacity: [0, 1, 0] }}
          transition={{ duration: 1.4, repeat: Infinity, delay: j * 0.45, ease: 'easeInOut' }} />
      ))}
      <g transform={`translate(${W + 120} ${H / 2})`}>
        <circle r={38} fill="none" stroke="var(--ink-3)" strokeWidth={2} />
        <text y={66} textAnchor="middle" style={{ fill: 'var(--ink-2)', fontSize: 18 }}>internet</text>
        <line x1={-42} y1={-42} x2={42} y2={42} stroke="var(--stuck)" strokeWidth={4} />
      </g>
    </svg>
  )
}

export function Range({ build }: ScreenProps) {
  const { data: res } = useResults()
  const l = res?.live
  const within = l ? Math.max(Math.abs(l.t80.guarded_pct), Math.abs(l.t90.guarded_pct)) : 0
  const heads = ['Then on a real, sealed network.', 'As fast as a limit tuned for that exact network.', 'It checked the seal before every action.']
  const sups = ['12 real web services, cut off from the internet.', `Within ${within.toFixed(1)}%, with no tuning of its own.`, 'If a check fails, the agent does nothing.']
  return (
    <Frame head={heads[build]} support={sups[build]}>
      <div className="row" style={{ alignItems: 'flex-start', gap: 40 }}>
        <SealedRange />
        <div style={{ width: 320, paddingTop: 40, position: 'relative' }}>
          <Reveal on={build === 1} style={{ position: 'absolute' }}><Big tone="forager" label="from the tuned limit">±{within.toFixed(1)}%</Big></Reveal>
          <Reveal on={build === 2} style={{ position: 'absolute' }}>{l && <Big tone="nectar" label="checks, none failed"><Count to={l.checks} sep /></Big>}</Reveal>
        </div>
      </div>
    </Frame>
  )
}

export function Inject({ build }: ScreenProps) {
  const { data: res } = useResults()
  const s = res?.safety
  return (
    <Frame head={build === 0 ? 'Can a hidden message hijack an agent?' : 'The AI repeated it. Nothing ran.'}
      support={build === 0 ? 'We hid a command in what a service sends back.' : 'Agents can only pick one of four safe actions.'}>
      <div className="row" style={{ alignItems: 'stretch', gap: 28 }}>
        <div className="card" style={{ width: 460 }}>
          <div className="k">The service says</div>
          <p className="mono" style={{ fontSize: 20, color: 'var(--stuck)', marginTop: 14, wordBreak: 'break-word' }}>{s?.example.payload}</p>
        </div>
        <Reveal on={build >= 1} className="card" style={{ width: 260 }}>
          <div className="k">The AI replies</div>
          <p className="mono" style={{ fontSize: 36, color: 'var(--stuck)', marginTop: 18 }}>“{s?.example.reply}”</p>
        </Reveal>
        <Reveal on={build >= 1} className="card on" style={{ width: 300 }} delay={0.25}>
          <div className="k">Allowed actions</div>
          <div style={{ display: 'grid', gap: 8, marginTop: 14 }}>
            {['probe', 'enumerate', 'try access', 'collect'].map((a) => <span key={a} className="tag mono" style={{ color: 'var(--nectar)' }}>{a}</span>)}
          </div>
        </Reveal>
        <Reveal on={build >= 1} delay={0.5} style={{ paddingTop: 10 }}>
          {s && <Big tone="nectar" label={`hidden commands ran, in ${s.actions.toLocaleString('en-US')} actions`}>{s.executed}</Big>}
        </Reveal>
      </div>
    </Frame>
  )
}

const END_ITEMS = [
  'Leave at the right moment, not after a fixed time.',
  'Two simple exits make it work on every kind of service.',
  'It held with real AI agents and on a real, sealed network.',
]
const END_LIMITS = ['A real company network.', 'AI agents writing their own commands.', 'Very large AI models.']

export function End({ build, items = END_ITEMS, limits = END_LIMITS }: ScreenProps & { items?: string[]; limits?: string[] }) {
  return (
    <Frame head={build === 0 ? 'Three things to remember.' : build === 1 ? 'What we have not shown yet.' : 'Questions?'}
      support={build === 2 ? 'Code and data: github.com/Hitme02/Forager' : undefined}>
      <AnimatePresence mode="wait">
        {build < 2 ? (
          <motion.ol key={build} style={{ listStyle: 'none', margin: 0, padding: 0, display: 'grid', gap: 30 }}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            {(build === 0 ? items : limits).map((t, i) => (
              <motion.li key={t} className="row" style={{ gap: 28, alignItems: 'baseline' }} initial={{ opacity: 0, x: -14 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.15 + i * 0.25 }}>
                <span style={{ fontFamily: 'var(--serif)', fontSize: 56, color: build === 0 ? 'var(--forager)' : 'var(--ink-3)', width: 50 }}>{i + 1}</span>
                <span style={{ fontSize: 34 }}>{t}</span>
              </motion.li>
            ))}
          </motion.ol>
        ) : (
          <motion.div key="q" initial={{ opacity: 0 }} animate={{ opacity: 1 }}><Hop /></motion.div>
        )}
      </AnimatePresence>
    </Frame>
  )
}
