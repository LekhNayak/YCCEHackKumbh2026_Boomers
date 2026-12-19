// Cost arithmetic for the "Cost & impact" section. Pure, so the claims shown in a demo are testable.
const finite = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)

/** Currency for a count of experiments. Null until the user types a rate: no rate is invented. */
export const dollars = (count: number, rate: number | null) =>
  rate !== null && Number.isFinite(rate) && rate >= 0 ? count * rate : null

export const fmtMoney = (v: number | null) =>
  v === null ? 'n/a' : `$${Math.round(v).toLocaleString('en-US')}`

/** Predicted targets minus the share still spot-checked in the lab (rounded up). Pct is clamped to 0-100. */
export function netAvoided(predicted: number, validatePct: number) {
  const pct = Number.isFinite(validatePct) ? Math.min(100, Math.max(0, validatePct)) : 0
  const checked = Math.ceil(predicted * pct / 100)
  return { checked, net: predicted - checked }
}

/** Fraction of the baseline's error removed (0.2 = 20 % lower MAE). Null when the baseline is unusable. */
export function maeReduction(model: number, baseline: number): number | null {
  return finite(model) && finite(baseline) && baseline > 0 ? (baseline - model) / baseline : null
}

/**
 * Labels the policy did not need: the round where its curve first reaches Random's final score
 * (linear between rounds), against the full budget. Curves include round 0. Zero when it never
 * gets there before the last round, never negative. Null for an unusable curve.
 */
export function labelsSaved(selected: number[], randomFinal: number, batch: number): number | null {
  const last = selected.length - 1
  if (last < 1 || !finite(randomFinal) || !selected.every(finite)) return null
  if (selected[last] < randomFinal) return 0
  const r = selected.findIndex(v => v >= randomFinal)
  if (r === 0) return last * batch
  const from = selected[r - 1]
  const reached = r - 1 + (randomFinal - from) / (selected[r] - from)
  return Math.max(0, (last - reached) * batch)
}

/** Same rule as GapTiles: a gap smaller than the Random seed SD is not evidence of a win. */
export const withinNoise = (gap: number | null, randomSd: number | null) =>
  randomSd === null || gap === null || Math.abs(gap) < randomSd
