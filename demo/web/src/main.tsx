import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource/fraunces/latin-600.css'
import '@fontsource/fraunces/latin-600-italic.css'
import '@fontsource/fraunces/latin-400-italic.css'
import '@fontsource/manrope/latin-400.css'
import '@fontsource/manrope/latin-500.css'
import '@fontsource/manrope/latin-600.css'
import '@fontsource/manrope/latin-700.css'
import '@fontsource/jetbrains-mono/latin-400.css'
import './deck/deck.css'
import Deck from './deck/Deck'
import { ATIS, type Talk } from './deck/talks'

// The conference talk is at /. Any extra talk in deck/local/ (not in git) is served at its own path.
const extra = import.meta.glob<{ talk: Talk }>('./deck/local/*.tsx', { eager: true })
const path = window.location.pathname.replace(/\//g, '')
const talk = Object.values(extra).map((m) => m.talk).find((t) => t.path === path) ?? ATIS
document.title = talk.title

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Deck talk={talk} />
  </StrictMode>,
)
