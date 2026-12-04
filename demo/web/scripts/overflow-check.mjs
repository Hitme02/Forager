// Flag text that spills out of its card, off the stage, or under the footer: node scripts/overflow-check.mjs [base-url]
import { chromium } from 'playwright-core'
import { walk } from './walk.mjs'

const base = process.argv[2] || 'http://127.0.0.1:8780'
const browser = await chromium.launch({ channel: 'chrome', headless: true })
const page = await browser.newPage({ viewport: { width: 1600, height: 900 } })
let bad = 0
for (const [id, b] of await walk(page, base)) {
  await page.goto('about:blank')
  await page.goto(`${base}/#/${id}/${b}`)
  await page.waitForTimeout(id === 'play' ? 6000 : 3200)
  const issues = await page.evaluate(() => {
    const out = []
    const stage = document.querySelector('.stage').getBoundingClientRect()
    const nav = document.querySelector('.nav').getBoundingClientRect()
    const visible = (el) => { let e = el; while (e && e !== document.body) { const s = getComputedStyle(e); if (s.opacity === '0' || s.visibility === 'hidden' || s.display === 'none') return false; e = e.parentElement } return true }
    const textNodes = [...document.querySelectorAll('.screen-wrap *')].filter((el) => [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()) && visible(el))
    for (const el of textNodes) {
      // measure the text itself, not its (possibly full-width) container
      const rg = document.createRange()
      rg.selectNodeContents(el)
      const r = rg.getBoundingClientRect()
      const t = el.textContent.trim().slice(0, 50)
      if (r.right > stage.right - 20 || r.left < stage.left || r.bottom > stage.bottom) out.push(`off stage: "${t}"`)
      else if (r.bottom > nav.top + 4 && r.right > nav.left + 300 && !el.closest('.p-verdict')) out.push(`under footer: "${t}"`)
      const card = el.closest('.card')
      if (card) {
        const c = card.getBoundingClientRect()
        if (r.right > c.right - 8 || r.bottom > c.bottom - 4 || r.left < c.left) out.push(`out of card: "${t}"`)
      }
      if (el.scrollWidth > el.clientWidth + 2 && getComputedStyle(el).overflow !== 'visible') out.push(`clipped: "${t}"`)
    }
    for (const svg of document.querySelectorAll('.screen-wrap svg text')) {
      if (!visible(svg)) continue
      const r = svg.getBoundingClientRect()
      const card = svg.closest('.card')
      if (card) { const c = card.getBoundingClientRect(); if (r.right > c.right - 6 || r.bottom > c.bottom) out.push(`svg text out of card: "${svg.textContent}"`) }
      if (r.right > stage.right - 20) out.push(`svg text off stage: "${svg.textContent}"`)
    }
    return [...new Set(out)]
  })
  if (issues.length) { bad += issues.length; console.log(`${id}/${b}:\n  ${issues.join('\n  ')}`) }
}
await browser.close()
console.log(bad ? `${bad} issue(s)` : 'no text outside its box')
process.exit(0)
