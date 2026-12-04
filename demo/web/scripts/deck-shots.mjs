// Screenshot every screen at each reveal: node scripts/deck-shots.mjs <outdir> [base-url] [ids...]
import { chromium } from 'playwright-core'
import { mkdirSync } from 'node:fs'
import { walk } from './walk.mjs'

const out = process.argv[2] || 'shots'
const base = process.argv[3] || 'http://127.0.0.1:8780'
const only = process.argv.slice(4)
mkdirSync(out, { recursive: true })
const WAIT = { start: 4200, team: 5200, play: 9000, locked: 5000, lockstep: 5200, mpi: 3600 }
const browser = await chromium.launch({ channel: 'chrome', headless: true })
const page = await browser.newPage({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1 })
const errors = []
page.on('pageerror', (e) => errors.push(String(e)))
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
for (const [id, b] of await walk(page, base)) {
  if (only.length && !only.includes(id)) continue
  await page.goto('about:blank')
  await page.goto(`${base}/#/${id}/${b}`)
  await page.waitForTimeout(WAIT[id] ?? 2600)
  await page.screenshot({ path: `${out}/${id}_${b}.png` })
}
await browser.close()
console.log(errors.length ? `ERRORS:\n${[...new Set(errors)].join('\n')}` : 'no page errors')
process.exit(0)
