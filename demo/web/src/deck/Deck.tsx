// The deck: a trail of chapters on top, one screen, and a button that says what happens next.
// Which screens and chapters it shows comes from the talk (talks.tsx).
import { AnimatePresence, MotionConfig, motion } from 'framer-motion'
import { useCallback, useEffect, useLayoutEffect, useState } from 'react'
import { useBackend } from '../lib/api'
import { hexPoints } from './hex'
import type { Def, Talk } from './talks'

function parseHash(screens: Def[]) {
  const m = window.location.hash.match(/^#\/([\w-]+)(?:\/(\d+))?/)
  const i = m ? screens.findIndex((s) => s.id === m[1]) : 0
  const idx = Math.max(0, i)
  const b = m?.[2] ? Math.min(Number(m[2]), screens[idx].steps.length) : 0
  return { i: idx, b }
}

function useScale() {
  const [s, set] = useState(1)
  useLayoutEffect(() => {
    const f = () => set(Math.min(window.innerWidth / 1600, window.innerHeight / 900))
    f()
    window.addEventListener('resize', f)
    return () => window.removeEventListener('resize', f)
  }, [])
  return s
}

function Mark() {
  return (
    <svg width="34" height="24" viewBox="-1 -1 36 26" aria-hidden>
      <polygon points={hexPoints(10, 12, 10)} fill="none" stroke="var(--ink-3)" strokeWidth="1.6" />
      <polygon points={hexPoints(24, 12, 10)} fill="none" stroke="var(--forager)" strokeWidth="1.6" />
      <circle cx="24" cy="12" r="3.4" fill="var(--forager)" />
    </svg>
  )
}

export default function Deck({ talk }: { talk: Talk }) {
  const SCREENS = talk.screens
  const CHAPTERS = talk.chapters
  const init = parseHash(SCREENS)
  const [idx, setIdx] = useState(init.i)
  const [build, setBuild] = useState(init.b)
  const scale = useScale()
  const backend = useBackend()
  const s = SCREENS[idx]

  useEffect(() => {
    const h = `#/${s.id}${build ? `/${build}` : ''}`
    if (window.location.hash !== h) window.history.replaceState(null, '', h)
  }, [s.id, build])
  useEffect(() => {
    const on = () => { const p = parseHash(SCREENS); setIdx(p.i); setBuild(p.b) }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [SCREENS])

  const go = useCallback((i: number, b = 0) => { setIdx(Math.max(0, Math.min(SCREENS.length - 1, i))); setBuild(b) }, [SCREENS])
  const next = useCallback(() => {
    if (build < s.steps.length) return setBuild(build + 1)
    if (idx < SCREENS.length - 1) go(idx + 1, 0)
  }, [build, s.steps.length, idx, go, SCREENS.length])
  const prev = useCallback(() => {
    if (build > 0) return setBuild(build - 1)
    if (idx > 0) go(idx - 1, SCREENS[idx - 1].steps.length)
  }, [build, idx, go, SCREENS])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement
      if (el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA')) return
      if (e.metaKey || e.ctrlKey || e.altKey) return
      const k = e.key
      if (k === 'ArrowRight' || k === 'PageDown' || (k === ' ' && el?.tagName !== 'BUTTON')) { e.preventDefault(); next() }
      else if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev() }
      else if (k === 'f' || k === 'F') { if (!document.fullscreenElement) document.documentElement.requestFullscreen?.(); else document.exitFullscreen?.() }
      else if (k === '0' || k === 'Home') go(0, 0)
      else if (/^[1-6]$/.test(k)) { const i = SCREENS.findIndex((x) => x.chapter === Number(k) - 1); if (i >= 0) go(i, 0) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [next, prev, go, SCREENS])

  const isLast = idx === SCREENS.length - 1 && build >= s.steps.length
  const label = build < s.steps.length ? s.steps[build] : s.cta
  const C = s.C

  return (
    <MotionConfig reducedMotion="user">
      <div className="viewport">
        <div className="stage" style={{ transform: `translate(-50%, -50%) scale(${scale})` }}>
          <header className="top">
            <div className={`brand${s.chapter < 0 ? ' away' : ''}`}><Mark />Forager</div>
            <nav className={`trail${s.chapter < 0 ? ' away' : ''}`} aria-label="Chapters">
              {CHAPTERS.map((c, i) => (
                <div key={c} className="trail-item">
                  {i > 0 && <span className={`trail-path${s.chapter >= i ? ' walked' : ''}`} />}
                  <button className={`trail-stop${s.chapter === i ? ' on' : s.chapter > i ? ' done' : ''}`}
                    aria-current={s.chapter === i ? 'step' : undefined}
                    onClick={() => go(SCREENS.findIndex((x) => x.chapter === i), 0)}>
                    <svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden><polygon points={hexPoints(0, 0, 6)} /></svg>
                    {c}
                  </button>
                </div>
              ))}
            </nav>
            <div className={`live${backend === 'live' ? ' on' : backend === 'offline' ? ' rec' : ''}`}
              title={backend === 'live' ? 'The Python backend is running: the playground runs the real scheduler' : 'Backend not reachable: the playground replays runs recorded earlier'}>
              <i />{backend === 'live' ? 'Live' : backend === 'offline' ? 'Recorded' : 'Connecting'}
            </div>
          </header>

          <AnimatePresence mode="wait">
            <motion.div key={s.id} className="screen-wrap" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
              <C build={build} />
            </motion.div>
          </AnimatePresence>

          <footer className="nav">
            {s.steps.length > 0 && (
              <div className="builds" aria-hidden>
                {Array.from({ length: s.steps.length + 1 }, (_, i) => <i key={i} className={i <= build ? 'on' : ''} />)}
              </div>
            )}
            {idx > 0 && <button className="back" onClick={prev}>Back</button>}
            <button className="next" onClick={next} disabled={isLast} style={idx === 0 ? { marginLeft: 'auto' } : undefined}>
              {isLast ? 'The end' : label}<span aria-hidden> →</span>
            </button>
          </footer>
        </div>
      </div>
    </MotionConfig>
  )
}
