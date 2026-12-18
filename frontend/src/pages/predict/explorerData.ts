import { ApiError } from '../../api/client'
import type { PredictionRun } from '../../api/types'
import { errMsg } from '../../lib/format'

export const DEFAULT_MODEL = 'phase30'
export const TOP_OPTIONS = [5, 8, 15, 30].map(v => ({ value: v, label: String(v) }))

/** Text for a bad Notice. A 409 busy answer gets a friendly sentence, not a retry loop. */
export function explain(e: unknown): string {
  return e instanceof ApiError && e.busy ? 'The backend is busy with another computation. Try again in a moment.' : errMsg(e)
}

/** Indices into run.shifts to chart: the top K positive and top K negative, ordered by |delta|. */
export function chartRows(run: PredictionRun, k: number, hideSelf: boolean): number[] {
  const open = run.shifts.map((_, i) => i).filter(i => !(hideSelf && run.shifts[i].is_self))
  const side = (sign: 1 | -1) => open
    .filter(i => Math.sign(run.shifts[i].delta) === sign)
    .sort((a, b) => sign * (run.shifts[b].delta - run.shifts[a].delta))
    .slice(0, k)
  return [...side(1), ...side(-1)].sort((a, b) => Math.abs(run.shifts[b].delta) - Math.abs(run.shifts[a].delta))
}

/** Genes shown in the ensemble card: the charted rows with the largest |final| value (at most 10). */
export function ensembleRows(run: PredictionRun, rows: number[]): number[] {
  return [...rows].sort((a, b) => Math.abs(run.final_values[b]) - Math.abs(run.final_values[a])).slice(0, 10)
}

export function memberLabel(name: string): string {
  if (name === 'mlp') return 'MLP'
  if (name === 'kernel') return 'Kernel Ridge'
  return name
}

export function memberColour(name: string): string {
  if (name === 'mlp') return 'var(--c-random)'
  if (name === 'kernel') return 'var(--c-ridge)'
  return 'var(--c-mean)'
}
