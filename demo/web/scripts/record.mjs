// Record the talk as a video: node scripts/record.mjs [out.mp4] [base-url]
// The page runs on a virtual clock and every frame is captured, so the result is a smooth 60 fps
// whatever the speed of the machine. Needs ffmpeg, Chrome, and the deck being served.
import { chromium } from 'playwright-core'
import { spawn } from 'node:child_process'
import { once } from 'node:events'

const out = process.argv[2] || 'forager-demo.mp4'
const base = process.argv[3] || 'http://127.0.0.1:8780'
const only = process.env.ONLY?.split(',')          // e.g. ONLY=play records one screen
const FPS = Number(process.env.FPS || 60)
const W = 1920
const H = 1080

/** Seconds to stay on each reveal of each screen, long enough to read it and see its scene play. */
const HOLD = {
  start: [6.6], team: [3.6, 4.4, 9.5], timeout: [6.6, 6.2, 4.2], bee: [6, 6.6], rule: [5.4, 7.4],
  locked: [6.6, 6.4], guard: [8.6, 4.6], sweep: [5.6], both: [4.4, 4.4], llm: [3.6, 4.2], gpu: [5],
  range: [4.4, 3.8, 4], inject: [4, 5.6], end: [5.4, 4, 4],
}

/** Runs in the page: time only moves when __step() says so. */
function virtualClock() {
  const real = { setTimeout: window.setTimeout.bind(window), fetch: window.fetch.bind(window) }
  const epoch = Date.now()
  let now = 0
  let id = 0
  let inflight = 0
  let frames = new Map()
  const timers = new Map()
  const started = new WeakMap()
  performance.now = () => now
  Date.now = () => epoch + now
  window.requestAnimationFrame = (cb) => { frames.set(++id, cb); return id }
  window.cancelAnimationFrame = (i) => frames.delete(i)
  const add = (cb, ms, every, args) => { timers.set(++id, { cb, at: now + Math.max(0, ms || 0), every, args }); return id }
  window.setTimeout = (cb, ms, ...a) => add(cb, ms, 0, a)
  window.setInterval = (cb, ms, ...a) => add(cb, ms, Math.max(1, ms || 0), a)
  window.clearTimeout = window.clearInterval = (i) => timers.delete(i)
  window.fetch = (...a) => { inflight++; return real.fetch(...a).finally(() => { inflight-- }) }
  delete Element.prototype.animate                 // framer-motion then animates on this clock too
  const settle = () => new Promise((r) => real.setTimeout(r, 0))
  window.__step = async (ms) => {
    now += ms
    for (const [k, t] of [...timers].sort((a, b) => a[1].at - b[1].at)) {
      while (timers.has(k) && t.at <= now) {
        if (t.every) t.at += t.every
        else timers.delete(k)
        t.cb(...t.args)
      }
    }
    const due = frames
    frames = new Map()
    for (const cb of due.values()) cb(now)
    await settle()
    for (let i = 0; inflight && i < 400; i++) await new Promise((r) => real.setTimeout(r, 5))
    await settle()
    for (const a of document.getAnimations()) {    // CSS transitions and animations
      if (!started.has(a)) { started.set(a, now); a.pause() }
      const t = now - started.get(a)
      if (t >= a.effect.getComputedTiming().endTime) a.finish()
      else a.currentTime = t
    }
  }
}

const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--hide-scrollbars', '--force-color-profile=srgb'] })
const page = await browser.newPage({ viewport: { width: W, height: H } })
page.on('pageerror', (e) => console.error('page error:', String(e)))
await page.addInitScript(virtualClock)
await page.goto(only ? `${base}/#/${only[0]}` : base)
await page.waitForSelector('.stage')
await page.evaluate(() => document.fonts.ready)
await page.evaluate(() => {
  const c = document.createElement('div')
  c.id = 'cursor'
  c.innerHTML = '<i></i><svg width="30" height="30" viewBox="0 0 24 24"><path d="M4 2l15 11.2-6.7.9L9 20.5z" fill="#fff" stroke="#0b120f" stroke-width="1.5" stroke-linejoin="round"/></svg>'
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:99;pointer-events:none;opacity:0'
  c.querySelector('i').style.cssText = 'position:absolute;left:-21px;top:-21px;width:52px;height:52px;border-radius:50%;border:3px solid #F5B841;opacity:0'
  document.body.append(c)
})
const cdp = await page.context().newCDPSession(page)
const ff = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-',
  '-c:v', 'libx264', '-preset', 'slow', '-crf', process.env.CRF || '22', '-tune', 'animation', '-pix_fmt', 'yuv420p',
  '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-x264-params', 'colorprim=bt709:transfer=bt709:colormatrix=bt709',
  '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] })

let n = 0
const cur = { x: W * 0.62, y: H * 0.7, show: 0, ring: 0 }
async function frame() {
  await page.evaluate(([ms, c]) => {
    const el = document.getElementById('cursor')
    el.style.transform = `translate(${c.x}px, ${c.y}px)`
    el.style.opacity = c.show
    const ring = el.querySelector('i')
    ring.style.opacity = c.ring > 0 ? 0.9 * (1 - c.ring) : 0
    ring.style.transform = `scale(${0.3 + c.ring})`
    return window.__step(ms)
  }, [1000 / FPS, cur])
  const { data } = await cdp.send('Page.captureScreenshot', { format: 'png', optimizeForSpeed: true })
  if (!ff.stdin.write(Buffer.from(data, 'base64'))) await once(ff.stdin, 'drain')
  n++
}
async function hold(s) { for (let i = 0; i < Math.round(s * FPS); i++) await frame() }
async function click(locator) {
  const b = await locator.boundingBox()
  const to = { x: b.x + b.width - 16, y: b.y + b.height * 0.72 }   // clear of the label
  const from = { x: cur.x, y: cur.y }
  const dist = Math.hypot(to.x - from.x, to.y - from.y)
  const steps = Math.max(1, Math.round(Math.min(0.9, 0.2 + dist / 1600) * FPS))
  for (let i = 1; i <= steps && dist > 4; i++) {
    const u = i / steps
    const e = u < 0.5 ? 4 * u ** 3 : 1 - (2 - 2 * u) ** 3 / 2
    cur.x = from.x + (to.x - from.x) * e
    cur.y = from.y + (to.y - from.y) * e
    cur.show = Math.min(1, cur.show + 0.08)
    await page.mouse.move(cur.x, cur.y)
    await frame()
  }
  await hold(0.12)
  await page.mouse.down()
  await page.mouse.up()
  for (let i = 1; i <= 0.35 * FPS; i++) { cur.ring = i / (0.35 * FPS); await frame() }
  cur.ring = 0
}
const chip = (name) => click(page.getByRole('button', { name, exact: true }).or(page.getByRole('radio', { name, exact: true })).first())
async function untilVerdict(max) {
  const t0 = n
  while ((n - t0) / FPS < max && !(await page.locator('.p-verdict > div:last-child.forager-ink, .p-verdict > div:last-child.timeout-ink').count())) await frame()
  console.log(`  run took ${((n - t0) / FPS).toFixed(1)} s`)
}

async function play() {
  await hold(0.6)
  await untilVerdict(60)
  await hold(2.2)
  await chip('Locked until it opens')
  await chip('60 steps')
  await untilVerdict(90)
  await hold(3)
}

const t0 = process.hrtime.bigint()
for (;;) {
  const [, id, b = '0'] = (await page.evaluate(() => location.hash)).match(/^#\/([\w-]+)(?:\/(\d+))?/) ?? [null, 'start']
  if (only && !only.includes(id)) break
  const at = n
  if (id === 'play') await play()
  else await hold(HOLD[id]?.[Number(b)] ?? 4)
  console.log(`${id}/${b}  ${((n - at) / FPS).toFixed(1)} s  (total ${(n / FPS).toFixed(1)} s, ${((Number(process.hrtime.bigint() - t0) / 1e6) / n).toFixed(0)} ms per frame)`)
  const next = page.locator('button.next')
  if (await next.isDisabled()) break
  await click(next)
}
ff.stdin.end()
await once(ff, 'close')
await browser.close()
console.log(`${out}: ${(n / FPS).toFixed(1)} s`)
