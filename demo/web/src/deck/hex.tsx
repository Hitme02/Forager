// The hexagon behind the brand mark and the chapter trail (a nod to the bee the idea comes from).
export function hexPoints(cx: number, cy: number, r: number): string {
  let s = ''
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i
    s += `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)} `
  }
  return s
}
