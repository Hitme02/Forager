// The ATIS 2026 talk: the scheduler, its results, and the security story.
import type { ComponentType } from 'react'
import { Gpu } from './screens/bed'
import { Guard, Locked } from './screens/catch'
import { Bee, Rule } from './screens/idea'
import { Play } from './screens/play'
import { Team, Timeout } from './screens/problem'
import { End, Inject, Range } from './screens/reality'
import { Both, Llm, Sweep } from './screens/results'
import { Title } from './screens/title'
import type { ScreenProps } from './ui'

export interface Def {
  id: string
  /** index into the talk's chapters; -1 for the landing screen, past the end for the close */
  chapter: number
  /** what pressing "next" does inside the screen, one label per reveal */
  steps: string[]
  /** what pressing "next" does once the screen is complete */
  cta: string
  C: ComponentType<ScreenProps>
}

export interface Talk {
  /** address the talk is served at: '' for the root */
  path: string
  title: string
  chapters: string[]
  screens: Def[]
}

export const ATIS: Talk = {
  path: '',
  title: 'Forager',
  chapters: ['Problem', 'Idea', 'Fix', 'Try it', 'Results', 'Real world'],
  screens: [
    { id: 'start', chapter: -1, steps: [], cta: 'Start', C: Title },
    { id: 'team', chapter: 0, steps: ['Show the value', 'Let them work'], cta: 'How it is done today', C: Team },
    { id: 'timeout', chapter: 0, steps: ['Two kinds of service', 'Pick the wrong limit'], cta: 'A better idea', C: Timeout },
    { id: 'bee', chapter: 1, steps: ['When does it leave?'], cta: 'Same idea for agents', C: Bee },
    { id: 'rule', chapter: 1, steps: ['Add the rule'], cta: 'The catch', C: Rule },
    { id: 'locked', chapter: 2, steps: ['Use the rule there'], cta: 'Our fix', C: Locked },
    { id: 'guard', chapter: 2, steps: ['Does it work?'], cta: 'Try it yourself', C: Guard },
    { id: 'play', chapter: 3, steps: [], cta: 'See the results', C: Play },
    { id: 'sweep', chapter: 4, steps: [], cta: 'Both kinds of service', C: Sweep },
    { id: 'both', chapter: 4, steps: ['Add Forager'], cta: 'With real AI agents', C: Both },
    { id: 'llm', chapter: 4, steps: ['Add Forager'], cta: 'Running it at scale', C: Llm },
    { id: 'gpu', chapter: 4, steps: [], cta: 'On a real network', C: Gpu },
    { id: 'range', chapter: 5, steps: ['Result', 'Safety'], cta: 'Can it be hijacked?', C: Range },
    { id: 'inject', chapter: 5, steps: ['What happened'], cta: 'Wrap up', C: Inject },
    { id: 'end', chapter: 6, steps: ['Not shown yet', 'Questions'], cta: '', C: End },
  ],
}
