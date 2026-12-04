// Chapter 3: the fix. Locked services stall the simple rule; Forager adds two ways to leave.
import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useMemo } from 'react'
import { fetchTrace, useLoad, useResults } from '../../lib/api'
import { derive, useTimeline } from '../../lib/trace'
import { gridLayout, KEY, Legend, netAt, NetMap } from '../net'
import { ExitScene, KindScene } from '../scenes'
import { Big, Frame, type ScreenProps } from '../ui'

const GRID = gridLayout(40, 10, 60)

export function Locked({ build }: ScreenProps) {
  const { data: res } = useResults()
  const { data: tr } = useLoad(() => fetchTrace('constant', 1.2, 'mvt', 0), [])
  const d = useMemo(() => (tr ? derive(tr) : null), [tr])
  const [f, restart] = useTimeline([d], 10, 3.5, build >= 1 && !!d, `locked-${build}`)
  useEffect(() => {
    if (!d || build < 1 || f < Math.min(d.n - 1, 120)) return
    const t = window.setTimeout(restart, 1500)
    return () => clearTimeout(t)
  }, [f, d, build, restart])
  const view = tr && d ? netAt(tr, d, f, GRID) : null
  const rb = res?.robust
  return (
    <Frame head={build === 0 ? 'The catch: some services give nothing, then everything.' : 'There, the simple rule gets stuck.'}
      support={build === 0 ? 'A login gives zero until the try that works.' : 'It waits for a drop that never comes, so no agent ever leaves.'}>
      <AnimatePresence mode="wait">
        {build === 0 ? (
          <motion.div key="kinds" className="cards" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="card" style={{ width: 610 }}><h3>Pays out slowly</h3><p>A little more each step, less and less.</p><div style={{ marginTop: 14 }}><KindScene kind="gradual" /></div></div>
            <div className="card" style={{ width: 610 }}><h3>Locked until it opens</h3><p>Nothing at all, then everything at once.</p><div style={{ marginTop: 14 }}><KindScene kind="locked" /></div></div>
          </motion.div>
        ) : (
          <motion.div key="run" className="row" style={{ alignItems: 'flex-start', gap: 80 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div>
              {view && <NetMap grid={GRID} cells={view.cells} agents={view.agents} tone="plain" frame={Math.floor(f)} robot={0.72} />}
              <Legend items={[KEY.agent('plain'), KEY.locked, KEY.stuck]} style={{ marginTop: 14 }} />
            </div>
            {rb && <div style={{ paddingTop: 40 }}><Big tone="stuck" label="runs finished">{rb.mvt_con_solved} of {rb.seeds}</Big></div>}
          </motion.div>
        )}
      </AnimatePresence>
    </Frame>
  )
}

export function Guard({ build }: ScreenProps) {
  const { data: res } = useResults()
  const p = Object.fromEntries((res?.robust.policies ?? []).map((x) => [x.key, x]))
  const g = p.guarded
  const faster = g && p.t60 ? (100 * (p.t60.dim.ticks! - g.dim.ticks!)) / p.t60.dim.ticks! : 0
  return (
    <Frame head={build === 0 ? 'Our fix: two ways to leave.' : 'One setting works on both kinds.'}
      support={build === 0 ? 'In the paper this is called GuardedMVT. Here we just call it Forager.' : 'Nothing is re-tuned for the kind of service.'}>
      <AnimatePresence mode="wait">
        {build === 0 ? (
          <motion.div key="gates" className="cards" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="card" style={{ width: 610 }}>
              <div className="k">Exit 1</div>
              <h3 style={{ marginTop: 6 }}>It paid, then fell below average</h3>
              <div style={{ marginTop: 18 }}><ExitScene exit={1} /></div>
            </div>
            <div className="card" style={{ width: 610 }}>
              <div className="k">Exit 2</div>
              <h3 style={{ marginTop: 6 }}>Nothing came in for 16 steps</h3>
              <div style={{ marginTop: 18 }}><ExitScene exit={2} /></div>
            </div>
          </motion.div>
        ) : (
          <motion.div key="res" className="row" style={{ gap: 70, alignItems: 'flex-start' }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <Big tone="forager" label="of runs finished, on both kinds">100%</Big>
            <div style={{ display: 'grid', gap: 22, paddingTop: 14 }}>
              <p style={{ margin: 0, fontSize: 28 }}><span className="forager-ink" style={{ fontWeight: 700 }}>{faster.toFixed(0)}% faster</span> than the best time limit on slow-payout services.</p>
              <p style={{ margin: 0, fontSize: 28, color: 'var(--ink-2)' }}>Slower than a limit tuned just for locked ones, but never stuck.</p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </Frame>
  )
}
