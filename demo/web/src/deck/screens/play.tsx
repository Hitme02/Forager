// Try it: a fixed time limit and Forager work the same network, side by side.
import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useMemo, useState } from 'react'
import { fetchTrace, LIVE_SEEDS, RECORDED_SEEDS, useBackend } from '../../lib/api'
import { derive, useTimeline, type Derived } from '../../lib/trace'
import type { PolicyKey, Regime, Trace } from '../../lib/types'
import { gridLayout, KEY, Legend, netAt, NetMap, TONE, type Tone } from '../net'
import { Chips, type ScreenProps } from '../ui'

const GRID = gridLayout(40, 10, 52, 15, 31)
const FPS = 14
const WALK_FPS = 4                    // slower while anyone walks between services, so walks can be followed

function useTrace(regime: Regime, sigma: number, policy: PolicyKey, seed: number) {
  const [s, set] = useState<{ t: Trace | null; d: Derived | null; err: string | null }>({ t: null, d: null, err: null })
  useEffect(() => {
    let live = true
    set({ t: null, d: null, err: null })
    fetchTrace(regime, sigma, policy, seed)
      .then((t) => live && set({ t, d: derive(t), err: null }))
      .catch((e) => live && set({ t: null, d: null, err: String(e.message || e) }))
    return () => { live = false }
  }, [regime, sigma, policy, seed])
  return s
}

/** Plain names for the deck (the server's labels use the paper's terms). */
function name(t: Trace): string {
  if (t.policy === 'guarded') return 'Forager'
  if (t.policy === 'mvt') return 'Simple rule'
  const n = t.label.match(/\d+/)?.[0]
  return t.policy === 'tuned' ? `Best time limit (${n} steps)` : `Time limit (${n} steps)`
}

function Side({ t, d, f, tone }: { t: Trace; d: Derived; f: number; tone: Tone }) {
  const ft = Math.min(f, d.n - 1)
  const fr = Math.floor(ft)
  const view = netAt(t, d, ft, GRID)
  const moves = d.moves[fr]
  const stuck = Array.from({ length: d.W }, (_, w) => d.stuck[fr * d.W + w]).reduce((a, b) => a + b, 0)
  const done = t.result.solved && fr >= t.result.ticks
  const gaveUp = !t.result.solved && fr >= d.n - 1
  return (
    <div className="p-side">
      <div className="p-name">
        <span className="dot" style={{ background: TONE[tone] }} />
        {name(t)}
        <span className="tick">step {fr}</span>
      </div>
      <NetMap grid={GRID} cells={view.cells} agents={view.agents} tone={tone} frame={fr} robot={0.66} />
      <div className="p-bar" aria-label="share of the goal collected"><i style={{ width: `${100 * d.progress[fr]}%` }} /></div>
      <div className="p-status">
        {done ? <span className="nectar-ink">Done in {t.result.ticks} steps</span>
          : gaveUp ? <span className="stuck-ink">Stuck. Never finishes.</span>
            : <span className="muted">working…</span>}
        <span className="p-stats">{moves} moves · <span className={stuck ? 'stuck-ink' : undefined}>{stuck} stuck now</span></span>
      </div>
    </div>
  )
}

export function Play(_: ScreenProps) {
  const backend = useBackend()
  const live = backend === 'live'
  const [regime, setRegime] = useState<Regime>('diminishing')
  const [sigma, setSigma] = useState(1.2)
  const [left, setLeft] = useState<PolicyKey>('tuned')
  const [seed, setSeed] = useState(0)
  useEffect(() => { if (!live && seed >= RECORDED_SEEDS) setSeed(0) }, [live, seed])

  const L = useTrace(regime, sigma, left, seed)
  const Rt = useTrace(regime, sigma, 'guarded', seed)
  const ready = !!(L.d && Rt.d)
  const n = ready ? Math.max(L.d!.n, Rt.d!.n) : 1
  const key = `${regime}-${sigma}-${left}-${seed}`
  const [f, restart] = useTimeline([L.d, Rt.d], FPS, WALK_FPS, ready, key)
  const finished = ready && f >= n - 1

  const verdict = useMemo(() => {
    if (!L.t || !Rt.t) return null
    const a = L.t.result.ticks
    const b = Rt.t.result.ticks
    if (a === b) return { cls: '', text: 'A tie on this network.' }
    const pctv = Math.round((100 * Math.abs(a - b)) / Math.max(a, b))
    return b < a
      ? { cls: 'forager-ink', text: `Forager finished ${pctv}% sooner.` }
      : { cls: 'timeout-ink', text: `The time limit finished ${pctv}% sooner here.` }
  }, [L.t, Rt.t])

  const seeds = live ? LIVE_SEEDS : RECORDED_SEEDS
  const err = L.err || Rt.err
  return (
    <div className="f-screen">
      <header className="f-words wide">
        <h1 className="f-head">Try it: a time limit against Forager.</h1>
      </header>
      <div className="p-controls" style={{ top: 112 }}>
        <div className="p-group"><span className="lbl">Kind of service</span>
          <Chips label="Kind of service" value={regime} onChange={setRegime} options={[{ v: 'diminishing', label: 'Pays out slowly' }, { v: 'constant', label: 'Locked until it opens' }]} />
        </div>
        <div className="p-group"><span className="lbl">Network</span>
          <Chips label="Network" value={sigma} onChange={setSigma} options={[{ v: 0, label: 'Even' }, { v: 0.6, label: 'Mixed' }, { v: 1.2, label: 'Very uneven' }]} />
        </div>
        <div className="p-group"><span className="lbl">Time limit</span>
          <Chips label="Time limit" value={left} onChange={setLeft} options={[
            { v: 'tuned', label: 'Best for this case', title: 'The limit tuned for exactly this kind of service and network' },
            { v: 't8', label: '8 steps' }, { v: 't60', label: '60 steps' },
          ]} />
        </div>
        <div className="p-group" style={{ marginLeft: 'auto', display: 'flex', gap: 10 }}>
          <button className="btn" onClick={() => setSeed((s) => (s + 1) % seeds)}>New network</button>
          <button className="btn" onClick={restart} disabled={!ready}>Replay</button>
        </div>
      </div>
      <div className="p-arena" style={{ top: 220 }}>
        {err ? (
          <div className="f-note" style={{ gridColumn: '1 / 3', fontSize: 20, alignSelf: 'center', textAlign: 'center' }}>{err}</div>
        ) : ready ? (
          <>
            <Side t={L.t!} d={L.d!} f={f} tone="timeout" />
            <Side t={Rt.t!} d={Rt.d!} f={f} tone="forager" />
          </>
        ) : (
          <div className="f-note" style={{ gridColumn: '1 / 3', alignSelf: 'center', textAlign: 'center', fontSize: 20 }}>
            <motion.span animate={{ opacity: [0.4, 1, 0.4] }} transition={{ repeat: Infinity, duration: 1.2 }}>Loading…</motion.span>
          </div>
        )}
      </div>
      <div className="p-verdict" style={{ bottom: 8 }}>
        <Legend items={[KEY.value, KEY.stuck, KEY.moving()]} style={{ fontSize: 15, gap: '6px 22px' }} />
        <AnimatePresence>
          {finished && verdict && (
            <motion.div key={key} className={verdict.cls} style={{ marginLeft: 'auto', fontWeight: 700, fontSize: 26 }} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
              {verdict.text}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
