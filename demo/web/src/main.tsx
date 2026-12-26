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
import { talk as PAGP } from './deck/pagp'
import { ATIS } from './deck/talks'

// The conference talk is at /, the course talk on running it in parallel at /pagp.
const path = window.location.pathname.replace(/\//g, '')
const talk = [PAGP].find((t) => t.path === path) ?? ATIS
document.title = talk.title

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Deck talk={talk} />
  </StrictMode>,
)
