// How we could test so much: a GPU runs whole test runs side by side.
import { motion } from 'framer-motion'
import { useEffect, useState } from 'react'
import { runGpu, useBackend, useResults } from '../../lib/api'
import type { GpuRun } from '../../lib/types'
import { Frame, type ScreenProps } from '../ui'

/** Test runs appearing: slowly, one at a time, or all at once. */
function Lane({ mode, label }: { mode: 'seq' | 'batch'; label: string }) {
  const N = 252
  const [k, setK] = useState(0)
  useEffect(() => {
    setK(0)
    const id = window.setInterval(() => setK((x) => (x >= N + (mode === 'seq' ? 40 : 6) ? 0 : x + (mode === 'seq' ? 1 : 42))), mode === 'seq' ? 90 : 170)
    return () => clearInterval(id)
  }, [mode])
  return (
    <div>
      <div style={{ fontSize: 20, color: 'var(--ink-2)', marginBottom: 12 }}>{label}</div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(42, 14px)', gap: 4 }}>
        {Array.from({ length: N }, (_, i) => (
          <i key={i} style={{ width: 14, height: 14, borderRadius: 3, background: i < k ? (mode === 'seq' ? 'var(--ink-3)' : 'var(--forager)') : 'var(--panel-2)', transition: 'background 0.15s' }} />
        ))}
      </div>
    </div>
  )
}

export function Gpu(_: ScreenProps) {
  const { data: res } = useResults()
  const backend = useBackend()
  const [run, setRun] = useState<{ busy: boolean; r?: GpuRun; err?: string }>({ busy: false })
  const p = res?.parallel
  const measure = () => {
    setRun({ busy: true })
    runGpu().then((r) => setRun({ busy: false, r })).catch((e) => setRun({ busy: false, err: String(e.message || e) }))
  }
  return (
    <Frame head={p ? `Testing at scale: ${p.gpu_speedup}× faster on a GPU.` : 'Testing at scale.'}
      support={p ? `About ${(p.gpu_eps / 1000).toFixed(0)},000 test runs a second on a laptop.` : ''}>
      <div style={{ display: 'grid', gap: 34 }}>
        <Lane mode="seq" label="One at a time (Python)" />
        <Lane mode="batch" label="All at once (GPU)" />
        <div className="row" style={{ gap: 20, minHeight: 44 }}>
          {run.r ? (
            <span style={{ fontSize: 20 }}>Measured now: <b className="forager-ink">{run.r.speedup}×</b> faster on this machine.</span>
          ) : run.busy ? (
            <motion.span className="f-note" style={{ fontSize: 20 }} animate={{ opacity: [0.4, 1, 0.4] }} transition={{ repeat: Infinity, duration: 1.2 }}>Measuring, about 5 seconds…</motion.span>
          ) : (
            <button className="btn" onClick={measure} disabled={backend !== 'live'} title={backend !== 'live' ? 'Needs the live backend: sh demo/present.sh' : undefined}>Measure it on this laptop</button>
          )}
          {run.err && <span className="stuck-ink" style={{ fontSize: 16 }}>{run.err}</span>}
        </div>
      </div>
    </Frame>
  )
}
