// Turn a recorded episode into what each animation frame needs: where every agent is,
// what every service still holds, and whether an agent is sitting on a service that pays nothing.
import { useEffect, useRef, useState } from 'react'
import type { Trace } from './types'

export interface Derived {
  n: number                     // frames (frame f = the state after tick f)
  S: number                     // services
  W: number                     // workers
  vmax: number
  collected: Float32Array       // n x S, cumulative value collected per service
  openAt: number[]              // frame a service was first opened (Infinity if never)
  cell: Int16Array              // n x W, service each worker is on (-1 moving)
  from: Int16Array              // n x W, while moving: the service it left
  to: Int16Array                // n x W, while moving: the service it is heading to
  along: Float32Array           // n x W, while moving: 0..1 of the way
  stuck: Uint8Array             // n x W, on a service that paid nothing for STUCK ticks
  progress: Float32Array        // n, share of the target reached
  moves: Int16Array             // n, cumulative number of agents that left a service
}

export const STUCK = 6

export function derive(t: Trace): Derived {
  const n = t.frames.length
  const S = t.services.length
  const W = t.frames[0]?.w.length ?? 0
  const collected = new Float32Array(n * S)
  const openAt = new Array<number>(S).fill(Infinity)
  const cell = new Int16Array(n * W)
  const from = new Int16Array(n * W).fill(-1)
  const to = new Int16Array(n * W).fill(-1)
  const along = new Float32Array(n * W)
  const stuck = new Uint8Array(n * W)
  const progress = new Float32Array(n)
  const moves = new Int16Array(n)
  const cur = new Float32Array(S)
  let sum = 0
  let mv = 0
  for (let f = 0; f < n; f++) {
    const fr = t.frames[f]
    for (const [s, v] of fr.c) { sum += v - cur[s]; cur[s] = v }
    for (const s of fr.o) if (openAt[s] === Infinity) openAt[s] = f
    collected.set(cur, f * S)
    progress[f] = t.target > 0 ? Math.min(1, sum / t.target) : 1
    for (let w = 0; w < W; w++) {
      cell[f * W + w] = fr.w[w]
      if (f > 0 && fr.w[w] === -1 && t.frames[f - 1].w[w] !== -1) mv++
    }
    moves[f] = mv
  }
  // moving agents: where from, where to, how far along
  for (let w = 0; w < W; w++) {
    let f = 0
    while (f < n) {
      if (cell[f * W + w] !== -1) { f++; continue }
      const a = f
      while (f < n && cell[f * W + w] === -1) f++
      const src = a > 0 ? cell[(a - 1) * W + w] : -1
      const dst = f < n ? cell[f * W + w] : src
      for (let k = a; k < f; k++) {
        from[k * W + w] = src
        to[k * W + w] = dst
        along[k * W + w] = (k - a + 1) / (f - a + 1)
      }
    }
    // stuck: working the same service, and it brought in almost nothing (under 5% of what the
    // service holds) over the last STUCK frames
    for (let k = STUCK; k < n; k++) {
      const s = cell[k * W + w]
      if (s < 0) continue
      let same = true
      for (let j = k - STUCK; j < k; j++) if (cell[j * W + w] !== s) { same = false; break }
      if (same && collected[k * S + s] - collected[(k - STUCK) * S + s] < 0.05 * t.services[s].v) stuck[k * W + w] = 1
    }
  }
  const vmax = Math.max(...t.services.map((s) => s.v))
  return { n, S, W, vmax, collected, openAt, cell, from, to, along, stuck, progress, moves }
}

/** A frame clock: counts up at `fps` while `playing`, restarts when `key` changes. */
export function useClock(n: number, fps: number, playing: boolean, key: string): [number, () => void] {
  const [f, setF] = useState(0)
  const [nonce, setNonce] = useState(0)
  const fRef = useRef(0)
  useEffect(() => { fRef.current = 0; setF(0) }, [key, nonce])
  useEffect(() => {
    if (!playing || n <= 1) return
    const id = window.setInterval(() => {
      if (fRef.current >= n - 1) return
      fRef.current += 1
      setF(fRef.current)
    }, 1000 / fps)
    return () => clearInterval(id)
  }, [n, fps, playing, key, nonce])
  return [f, () => setNonce((x) => x + 1)]
}

/**
 * A smooth clock over one or more recorded runs: a fractional frame that advances at `fps`
 * frames a second, but only at `moveFps` while any agent is walking between services, so the
 * walks are slow enough to follow. Restarts when `key` changes.
 */
export function useTimeline(ds: (Derived | null | undefined)[], fps: number, moveFps: number, playing: boolean, key: string): [number, () => void] {
  const [t, setT] = useState(0)
  const [nonce, setNonce] = useState(0)
  const cur = useRef(0)
  const runs = useRef(ds)
  runs.current = ds
  useEffect(() => { cur.current = 0; setT(0) }, [key, nonce])
  useEffect(() => {
    if (!playing) return
    const list = runs.current.filter((d): d is Derived => !!d)
    const n = Math.max(1, ...list.map((d) => d.n))
    const walking = (k: number) => list.some((d) => {
      for (const j of [k, k + 1]) {
        if (j >= d.n) continue
        for (let w = 0; w < d.W; w++) if (d.cell[j * d.W + w] < 0) return true
      }
      return false
    })
    let raf = 0
    let prev = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - prev) / 1000)
      prev = now
      if (cur.current < n - 1) {
        cur.current = Math.min(n - 1, cur.current + dt * (walking(Math.floor(cur.current)) ? moveFps : fps))
        setT(cur.current)
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, key, nonce, fps, moveFps])
  return [t, () => setNonce((x) => x + 1)]
}
