/** Pure numeric helpers shared by the hand-written SVG charts. No DOM, no React. */

export const isFiniteNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** [min, max] of the finite values, or null when there are none. */
export function extent(values: readonly (number | null | undefined)[]): [number, number] | null {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (isFiniteNumber(v)) {
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
  }
  return lo <= hi ? [lo, hi] : null
}

const STEPS = [1, 2, 2.5, 5, 10]

/** About `count` evenly spaced "nice" ticks (steps of 1, 2, 2.5, 5 or 10 times a power of ten) covering [min, max]. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return []
  let lo = Math.min(min, max)
  let hi = Math.max(min, max)
  if (hi - lo < 1e-12) {
    const d = Math.abs(lo) * 0.1 || 1
    lo -= d
    hi += d
  }
  const raw = (hi - lo) / Math.max(1, count - 1)
  const mag = 10 ** Math.floor(Math.log10(raw))
  const norm = raw / mag
  const step = (STEPS.find(s => norm <= s) ?? 10) * mag
  const ticks: number[] = []
  for (let k = Math.floor(lo / step); k <= Math.ceil(hi / step); k++) {
    ticks.push(Number((k * step).toFixed(12)))
  }
  return ticks
}

/** Runs of consecutive finite indices. A null (or undefined) value breaks the run, so it is a gap, never a zero. */
export function contiguousRuns(values: readonly (number | null | undefined)[]): number[][] {
  const runs: number[][] = []
  let cur: number[] = []
  values.forEach((v, i) => {
    if (isFiniteNumber(v)) {
      cur.push(i)
    } else if (cur.length) {
      runs.push(cur)
      cur = []
    }
  })
  if (cur.length) runs.push(cur)
  return runs
}

/** Ordinary least-squares line. Descriptive only. Null when the fit is undefined. */
export function linearFit(points: readonly { x: number; y: number }[]): { slope: number; intercept: number } | null {
  const n = points.length
  if (n < 2) return null
  let sx = 0
  let sy = 0
  let sxx = 0
  let sxy = 0
  for (const p of points) {
    sx += p.x
    sy += p.y
    sxx += p.x * p.x
    sxy += p.x * p.y
  }
  const den = n * sxx - sx * sx
  if (Math.abs(den) < 1e-12) return null
  const slope = (n * sxy - sx * sy) / den
  return { slope, intercept: (sy - slope * sx) / n }
}
