// The landing screen. The mark is the whole idea in one move: a cell runs dry, and the agent
// leaves it for a full one.
import { motion } from 'framer-motion'
import { arc, Box, Robot, useElapsed } from '../net'
import { Sparks } from '../scenes'
import { ease, type ScreenProps } from '../ui'

const AUTHORS = 'Manas M. N.  ·  Chhavi Pareek  ·  Hitarth Mehra  ·  Chetan M. Patil'
const PLACE = 'Department of Computer Science and Engineering, R.V. College of Engineering, Bengaluru'

const S = 128
const A = { x: 8, y: 70 }
const B = { x: A.x + S + 64, y: 70 }
const clamp = (x: number) => Math.max(0, Math.min(1, x))
const smooth = (x: number) => { const u = clamp(x); return u * u * (3 - 2 * u) }

/** The whole idea in one move: a service runs low, and the agent walks away to a full one. */
function Mark() {
  const t = useElapsed(3.4)
  const fullB = 0.92 * smooth((t - 0.25) / 0.8)
  const drainA = 0.92 - 0.86 * smooth((t - 0.4) / 1.25)
  const go = clamp((t - 1.55) / 1.3)
  const home = { x: A.x + S / 2, y: A.y - 1 }
  const dest = { x: B.x + S / 2, y: B.y - 1 }
  const p = arc(home, dest, smooth(go), 80)
  return (
    <svg width={B.x + S + 10} height={S + A.y + 10} viewBox={`0 0 ${B.x + S + 10} ${S + A.y + 10}`} aria-hidden style={{ overflow: 'visible' }}>
      <Box x={A.x} y={A.y} s={S} level={drainA} lin busy />
      <Box x={B.x} y={B.y} s={S} level={fullB} lin target={go > 0 && go < 1} color="var(--forager)" busy={go >= 1} />
      {go > 0 && go < 1 && <path d={`M ${p.x} ${p.y} Q ${(1 - go) * p.cx + go * dest.x} ${(1 - go) * p.cy + go * dest.y} ${dest.x} ${dest.y}`} fill="none" stroke="var(--forager)" strokeWidth={3} strokeDasharray="2 8" strokeLinecap="round" />}
      <Sparks x={go >= 1 ? dest.x : home.x} y={home.y + 2} t={t} on={(t > 0.4 && t < 1.6) || go >= 1} />
      {go >= 1 && <rect x={B.x - 1} y={B.y - 1} width={S + 2} height={S + 2} rx={S * 0.17} fill="none" stroke="var(--forager)" strokeWidth={3} />}
      <Robot x={p.x} y={p.y} s={1.7} color="var(--forager)" mood={go > 0 && go < 1 ? 'walk' : 'ok'} />
    </svg>
  )
}

export function Title({ sub = 'Foraging-based scheduling for parallel penetration-testing agents', venue = 'ATIS 2026 · PAPER 452', credits = true }: ScreenProps & { sub?: string; venue?: string; credits?: boolean }) {
  return (
    <div className="f-screen" style={{ inset: 0 }}>
      <div className="t-center">
        <div className="t-lockup">
          <Mark />
          <h1 className="t-word">
            <motion.span style={{ display: 'inline-block' }} initial={{ x: '-30%', opacity: 0 }} animate={{ x: 0, opacity: 1 }} transition={{ duration: 1, ease, delay: 1.9 }}>
              Forager
            </motion.span>
          </h1>
        </div>
        <motion.p className="t-line" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7, ease, delay: 2.5 }}>
          Knowing when to walk away.
        </motion.p>
        <motion.p className="t-sub" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7, ease, delay: 2.75 }}>
          {sub}
        </motion.p>
      </div>
      {credits && <motion.div className="t-credits" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.8, delay: 3.1 }}>
        <div className="who">{AUTHORS}</div>
        <div>{PLACE}</div>
        <div className="venue">{venue}</div>
      </motion.div>}
    </div>
  )
}
