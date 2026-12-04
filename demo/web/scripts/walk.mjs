// Every screen and reveal of a talk, found by pressing Next until the deck ends: [['start', 0], ['team', 0], ['team', 1], ...]
export async function walk(page, base) {
  await page.goto(base)
  await page.waitForSelector('.stage')
  const out = []
  for (;;) {
    await page.waitForTimeout(60)
    const [, id, b] = (await page.evaluate(() => location.hash)).match(/^#\/([\w-]+)(?:\/(\d+))?/) ?? []
    const last = out.at(-1)
    if (!id || (last && last[0] === id && last[1] === Number(b ?? 0))) return out
    out.push([id, Number(b ?? 0)])
    await page.keyboard.press('ArrowRight')
  }
}
