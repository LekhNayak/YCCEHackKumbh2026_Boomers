import { ApiError } from '../../api/client'
import type { AppConfig, PredictionRun } from '../../api/types'
import { errMsg } from '../../lib/format'

/** Last resort only: used when /api/config has not arrived yet. */
export const DEFAULT_MODEL = 'phase30'

/** Registry kinds that are fitted from the archive at load time, with no checkpoint file. */
const ARCHIVE_ONLY = ['mean', 'ridge', 'vcnext']

/** True when `name` needs the Phase 3.0 checkpoint on disk. Asked of the kind, not the name. */
export function needsCheckpoint(config: AppConfig | null, line: string, name: string): boolean {
  const kind = config?.prediction_models?.[line]?.find(m => m.name === name)?.kind
  return kind !== undefined && !ARCHIVE_ONLY.includes(kind)
}

/** Kinds whose adapter exposes no calibrated sigma: the baselines and the family views. */
const NO_UNCERTAINTY = ['mean', 'ridge', 'family']

/** Models for `line` that can answer "how wrong is this one likely to be?". */
export function uncertaintyModels(config: AppConfig | null, line: string): string[] {
  return (config?.prediction_models?.[line] ?? [])
    .filter(m => !NO_UNCERTAINTY.includes(m.kind))
    .map(m => m.name)
}

/**
 * The Stage 1 model to use for `line`: the server's ranking, which already skips models
 * whose checkpoint or archive is missing. No page picks a model by name.
 */
export function bestModel(config: AppConfig | null, line: string): string {
  return config?.recommended_model?.[line]
    ?? config?.prediction_models?.[line]?.[0]?.name
    ?? DEFAULT_MODEL
}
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

const MEMBER: Record<string, string> = {
  mlp: 'MLP', kernel: 'Kernel Ridge',
  // Paired-screen transfer: the donor-only prediction and the recipient-only remainder.
  transfer_anchor: 'Transfer anchor', context_kernel: 'Context kernel',
}
export function memberLabel(name: string): string {
  return MEMBER[name] ?? name.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase())
}

export function memberColour(name: string): string {
  if (name === 'mlp') return 'var(--c-random)'
  if (name === 'kernel') return 'var(--c-ridge)'
  return 'var(--c-mean)'
}

/** Member keys to chart, in a stable order: the ensemble pair first when present. */
export function memberKeys(run: PredictionRun): string[] {
  const all = Object.keys(run.members ?? {})
  const lead = ['mlp', 'kernel'].filter(k => all.includes(k))
  return [...lead, ...all.filter(k => !lead.includes(k))].slice(0, 2)
}

/** True when the members average to the prediction. An additive decomposition does not. */
export function membersAreMixture(run: PredictionRun): boolean {
  return !(run.metadata?.members_are ?? '').includes('not a mixture')
}
