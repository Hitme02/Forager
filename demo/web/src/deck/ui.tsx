// Shared pieces: the screen frame (headline on top, one picture below), reveals, counters, chips.
import { AnimatePresence, animate, motion, type MotionStyle } from 'framer-motion'
import { useEffect, useRef, useState, type ReactNode } from 'react'

export interface ScreenProps {
  build: number
}

export const ease = [0.2, 0.7, 0.2, 1] as const

export function Swap({ k, children }: { k: string; children: ReactNode }) {
  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.div key={k} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.34, ease }}>
        {children}
      </motion.div>
    </AnimatePresence>
  )
}

/** Headline and one supporting line at the top; the picture fills the space below. */
export function Frame({ head, support, children, wide }: { head: string; support?: string; children?: ReactNode; wide?: boolean }) {
  return (
    <div className="f-screen">
      <header className={`f-words${wide ? ' wide' : ''}`}>
        <Swap k={head}><h1 className="f-head">{head}</h1></Swap>
        {support !== undefined && <Swap k={support}><p className="f-support">{support}</p></Swap>}
      </header>
      <div className="f-visual">{children}</div>
    </div>
  )
}

export function Reveal({ on, children, delay = 0, style, className, y = 16 }: { on: boolean; children: ReactNode; delay?: number; style?: MotionStyle; className?: string; y?: number }) {
  return (
    <motion.div className={className} style={style} initial={false} animate={{ opacity: on ? 1 : 0, y: on ? 0 : y }}
      transition={{ duration: 0.5, delay: on ? delay : 0, ease }}>
      {children}
    </motion.div>
  )
}

/** A number that counts up to its value. */
export function Count({ to, digits = 0, duration = 1.1, sep = false }: { to: number; digits?: number; duration?: number; sep?: boolean }) {
  const [v, setV] = useState(0)
  const prev = useRef(0)
  useEffect(() => {
    const c = animate(prev.current, to, { duration, ease: [0.2, 0.7, 0.2, 1], onUpdate: setV })
    prev.current = to
    return () => c.stop()
  }, [to, duration])
  return <>{sep ? Math.round(v).toLocaleString('en-US') : v.toFixed(digits)}</>
}

/** One big number with a short label under it. */
export function Big({ children, label, tone, style }: { children: ReactNode; label: ReactNode; tone?: 'forager' | 'stuck' | 'nectar' | 'timeout'; style?: MotionStyle }) {
  return (
    <motion.div className="f-big" style={style}>
      <div className={`n ${tone || ''}`}>{children}</div>
      <div className="l">{label}</div>
    </motion.div>
  )
}

export function Chips<T extends string | number>({ value, options, onChange, label }: { value: T; options: { v: T; label: string; title?: string; disabled?: boolean }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="f-chips" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.v)} role="radio" aria-checked={value === o.v} title={o.title} disabled={o.disabled}
          className={`f-chip${value === o.v ? ' on' : ''}`} onClick={() => onChange(o.v)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Note({ children, style }: { children: ReactNode; style?: MotionStyle }) {
  return <motion.p className="f-note" style={style}>{children}</motion.p>
}

export const pct = (x: number, d = 0) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(d)}%`

/** "x,y x,y ..." (polyline points) as an SVG path, so framer-motion can draw it in with pathLength. */
export const toPath = (pts: string) => 'M' + pts.trim().split(/\s+/).join(' L')

/** Draw a path in. framer-motion 11's types reject pathLength on SVG elements, though it animates it. */
export const drawIn = (duration = 1.1, delay = 0) =>
  ({ initial: { pathLength: 0 }, animate: { pathLength: 1 }, transition: { duration, delay, ease: 'easeOut' } }) as unknown as Record<string, never>
