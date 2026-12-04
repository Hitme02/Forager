// Data layer: the live backend first, the recorded copies in /data when it is not running.
import { useEffect, useState, useSyncExternalStore } from 'react'
import type { GpuRun, PolicyKey, Regime, Results, Trace } from './types'

export type BackendState = 'checking' | 'live' | 'offline'

let state: BackendState = 'checking'
const listeners = new Set<() => void>()
function setState(s: BackendState) {
  if (s !== state) {
    state = s
    listeners.forEach((l) => l())
  }
}

async function ping(): Promise<void> {
  try {
    const ctl = new AbortController()
    const t = setTimeout(() => ctl.abort(), 1500)
    const r = await fetch('/api/health', { signal: ctl.signal, cache: 'no-store' })
    clearTimeout(t)
    const ok = r.ok && (await r.json().catch(() => null))?.ok === true
    setState(ok ? 'live' : 'offline')
  } catch {
    setState('offline')
  }
}
ping()
setInterval(ping, 8000)

export function useBackend(): BackendState {
  return useSyncExternalStore((cb) => {
    listeners.add(cb)
    return () => listeners.delete(cb)
  }, () => state)
}

/** Seeds kept in the recorded copies (demo/export.py RECORDED_SEEDS); live runs take 0 to 19. */
export const RECORDED_SEEDS = 4
export const LIVE_SEEDS = 20

async function json<T>(r: Response): Promise<T> {
  const d = await r.json().catch(() => null)
  if (d === null) throw new TypeError(`HTTP ${r.status}: no backend`)
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`)
  return d as T
}

const traceCache = new Map<string, Promise<Trace>>()

export function fetchTrace(regime: Regime, sigma: number, policy: PolicyKey, seed: number): Promise<Trace> {
  const key = `${regime}_${sigma.toFixed(1)}_${policy}_${seed}`
  const hit = traceCache.get(key)
  if (hit) return hit
  const p = (async () => {
    if (state !== 'offline') {
      try {
        const t = await json<Trace>(await fetch(`/api/trace?regime=${regime}&sigma=${sigma}&policy=${policy}&seed=${seed}`))
        setState('live')
        return { ...t, origin: 'live' as const }
      } catch (e) {
        if (!(e instanceof TypeError)) throw e
        setState('offline')
      }
    }
    if (seed >= RECORDED_SEEDS) throw new Error('This network needs the live backend: start it with sh demo/present.sh')
    const r = await fetch(`/data/traces/${key}.json`)
    if (!r.ok) throw new Error(`missing recorded run ${key}`)
    return { ...((await r.json()) as Trace), origin: 'recorded' as const }
  })()
  traceCache.set(key, p)
  p.catch(() => traceCache.delete(key))
  return p
}

let resultsP: Promise<Results> | null = null
export function fetchResults(): Promise<Results> {
  resultsP ??= fetch('/data/results.json').then((r) => {
    if (!r.ok) throw new Error('missing data/results.json: run demo/export.py')
    return r.json() as Promise<Results>
  })
  return resultsP
}

export async function runGpu(): Promise<GpuRun> {
  return json<GpuRun>(await fetch('/api/gpu', { method: 'POST' }))
}

export function useLoad<T>(fn: () => Promise<T>, deps: unknown[]): { data: T | undefined; error: string | null } {
  const [s, set] = useState<{ data: T | undefined; error: string | null }>({ data: undefined, error: null })
  useEffect(() => {
    let live = true
    fn().then((data) => live && set({ data, error: null })).catch((e) => live && set({ data: undefined, error: String(e.message || e) }))
    return () => { live = false }
  }, deps) // eslint-disable-line react-hooks/exhaustive-deps
  return s
}

export const useResults = () => useLoad(fetchResults, [])
