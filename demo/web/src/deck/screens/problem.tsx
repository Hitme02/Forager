// Chapter 1: the problem. A team of agents on an uneven network, and the fixed time limit used today.
import { useEffect, useMemo } from 'react'
import { fetchTrace, useLoad, useResults } from '../../lib/api'
import { derive, useTimeline } from '../../lib/trace'
import { Box, gridLayout, KEY, Legend, netAt, NetMap } from '../net'
import { KindScene, LimitScene } from '../scenes'
import { Big, Count, Frame, Reveal, type ScreenProps } from '../ui'

const GRID = gridLayout(40, 10, 66)

const TEAM_HEADS = ['Eight AI agents explore a network together.', 'A few services hold most of the value.', 'So when should an agent move on?']
const TEAM_SUPS = [
  'Each one works on one of 40 services at a time.',
  'Green shows what each one holds. The agents cannot see it in advance.',
  'Red: an agent stuck on a service that has run dry.',
]

export function Team({ build, heads = TEAM_HEADS, sups = TEAM_SUPS }: ScreenProps & { heads?: string[]; sups?: string[] }) {
  const { data: res } = useResults()
  const { data: tr } = useLoad(() => fetchTrace('diminishing', 1.2, 't60', 0), [])
  const d = useMemo(() => (tr ? derive(tr) : null), [tr])
  const playing = build >= 2 && !!d
  const [f, restart] = useTimeline([d], 12, 3.5, playing, `team-${build}`)
  useEffect(() => {
    if (!d || !playing || f < d.n - 1) return
    const t = window.setTimeout(restart, 2500)
    return () => clearTimeout(t)
  }, [f, d, playing, restart])

  const ft = build >= 2 ? f : 0
  const fr = Math.floor(ft)
  const view = tr && d ? netAt(tr, d, ft, GRID, { showStuck: build >= 2 }) : null
  const stuck = d && build >= 2 ? Array.from({ length: d.W }, (_, w) => d.stuck[fr * d.W + w]).reduce((a, b) => a + b, 0) : 0
  const keys = build < 1
    ? [KEY.agent(), { g: <Box x={-12} y={-12} s={24} level={0} hidden />, t: 'a service: what it holds is unknown' }]
    : build < 2 ? [KEY.agent(), KEY.value] : [KEY.agent(), KEY.value, KEY.stuck, KEY.moving()]
  return (
    <Frame head={heads[build]} support={sups[build]}>
      <div className="row" style={{ alignItems: 'flex-start', gap: 90 }}>
        <div>
          {view && <NetMap grid={GRID} cells={view.cells} agents={view.agents} hidden={build < 1} frame={fr} robot={0.8} />}
          <Legend items={keys} style={{ marginTop: 14 }} />
        </div>
        <div style={{ paddingTop: 60, width: 380, position: 'relative' }}>
          <Reveal on={build === 1 && !!res} style={{ position: 'absolute' }}>
            {res && <Big tone="nectar" label="of the value is in just 8 of the 40 services"><Count to={100 * res.range0.top8_share} />%</Big>}
          </Reveal>
          <Reveal on={build >= 2} style={{ position: 'absolute' }}>
            <Big tone="stuck" label="agents stuck right now">{stuck}<span className="muted" style={{ fontSize: 56 }}> / 8</span></Big>
          </Reveal>
        </div>
      </div>
    </Frame>
  )
}

export function Timeout({ build }: ScreenProps) {
  const { data: res } = useResults()
  const p = Object.fromEntries((res?.robust.policies ?? []).map((x) => [x.key, x]))
  const wrongCon = p.t60 && p.t8 ? p.t60.con.ticks! / p.t8.con.ticks! : 0
  const wrongDim = p.t60 && p.t8 ? p.t8.dim.ticks! / p.t60.dim.ticks! : 0
  const heads = ['Today, agents use a fixed time limit.', 'But the best limit depends on the service.', `The wrong limit makes the job up to ${wrongCon.toFixed(1)}× slower.`]
  const sups = ['Work for a set number of steps, then leave, whatever the service is giving.', 'And an agent cannot tell which kind it is facing.', 'Nobody knows in advance which limit is right.']
  const kinds = [
    { h: 'Pays out slowly', p: 'Files to collect: big ones first, then smaller.', best: 60, wrong: `With 8 steps: ${wrongDim.toFixed(1)}× slower`, kind: 'gradual' as const },
    { h: 'Locked until it opens', p: 'A login that may work on any try.', best: 8, wrong: `With 60 steps: ${wrongCon.toFixed(1)}× slower`, kind: 'locked' as const },
  ]
  return (
    <Frame head={heads[build]} support={sups[build]}>
      {build === 0 ? (
        <div className="cards">
          {[true, false].map((rich, i) => (
            <Reveal key={String(rich)} on delay={i * 0.2} className="card" style={{ width: 620 }}>
              <h3>{rich ? 'On a rich service' : 'On a poor service'}</h3>
              <div style={{ marginTop: 18 }}><LimitScene rich={rich} /></div>
            </Reveal>
          ))}
        </div>
      ) : (
        <div className="cards">
          {kinds.map((k, i) => (
            <Reveal key={k.h} on delay={i * 0.15} className="card" style={{ width: 610 }}>
              <h3>{k.h}</h3>
              <p>{k.p}</p>
              <div style={{ margin: '14px 0 0' }}><KindScene kind={k.kind} /></div>
              <p>Best limit: <b className="timeout-ink">{k.best} steps</b></p>
              <Reveal on={build >= 2}><p className="stuck-ink" style={{ fontWeight: 700, marginTop: 6 }}>{k.wrong}</p></Reveal>
            </Reveal>
          ))}
        </div>
      )}
    </Frame>
  )
}
