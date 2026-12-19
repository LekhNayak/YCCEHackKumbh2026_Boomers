import type { BenchmarkSource } from '../../api/types'

// Shapes read from outputs/live_demo/*/benchmark.json (array of per-dataset runs, PDS ALC-AUC)
// and outputs/live_demo/calibrated_comparison/summary.json (object keyed by dataset).
type Obj = Record<string, unknown>
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v)
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const str = (v: unknown): string | null => (typeof v === 'string' && v !== '' ? v : null)

const SOURCE_LABEL: Record<string, string> = {
  phase30_2026: 'Phase 3.0, split 2026',
  phase26_2026: 'Phase 2.6, split 2026',
  grouped_2026: 'Name-group stress test',
  calibrated_grouped_2026: 'Calibrated name-group stress test',
  confirmation_777: 'Confirmation, split 777',
  calibrated_comparison: 'Calibrated comparison, six splits',
}
export const sourceLabel = (id: string) => SOURCE_LABEL[id] ?? id

export interface ArchiveRun {
  sourceId: string; source: string; dataset: string
  policy: string | null; model: string | null; splitSeed: number | null; splitMode: string | null
  randomSeeds: number | null
  selected: number; randomMean: number | null; randomSd: number | null; gain: number
  rhoRaw: number | null; rhoCal: number | null
}
export interface SplitLine {
  dataset: string; selected: number | null; hybrid: number | null; random: number | null; ridge: number | null
  gain: number | null; gainSd: number | null; wins: number; n: number
  splitGains: { seed: number | null; gain: number | null }[]
}
export interface Archive {
  runs: ArchiveRun[]
  splits: SplitLine[]
  /** Entries that were not in the expected shape; shown as an "unreadable" note, never rendered. */
  skipped: string[]
}

function parseRun(item: unknown, sourceId: string): ArchiveRun | null {
  if (!isObj(item) || !isObj(item.alc_auc)) return null
  const alc = item.alc_auc
  const dataset = str(item.dataset)
  const selected = num(alc.selected)
  const randomMean = num(item.random_mean)
  const gain = num(item.gain) ?? (selected !== null && randomMean !== null ? selected - randomMean : null)
  if (!dataset || selected === null || gain === null) return null
  const cfg: Obj = isObj(item.config) ? item.config : {}
  const sp: Obj = isObj(item.final_spearman) ? item.final_spearman : {}
  return {
    sourceId, source: sourceLabel(sourceId), dataset, selected, randomMean, randomSd: num(item.random_sd), gain,
    policy: str(cfg.policy), model: str(cfg.model), splitSeed: num(cfg.split_seed), splitMode: str(cfg.split_mode),
    randomSeeds: Array.isArray(cfg.random_seeds) ? cfg.random_seeds.length : null,
    rhoRaw: num(sp.raw), rhoCal: num(sp.calibrated),
  }
}

function parseSplit(dataset: string, v: unknown): SplitLine | null {
  if (!isObj(v) || !isObj(v.means)) return null
  const m = v.means
  const gain = num(m.gain)
  const wins = num(v.wins)
  if (gain === null || wins === null || !Array.isArray(v.splits)) return null
  const splits = (v.splits as unknown[]).filter(isObj)
  return {
    dataset, selected: num(m.calibrated_hybrid), hybrid: num(m.hybrid), random: num(m.random_mean_5), ridge: num(m.ridge),
    gain, gainSd: num(v.gain_sd), wins, n: splits.length,
    splitGains: splits.map(s => ({ seed: num(s.seed), gain: num(s.gain) })),
  }
}

export function parseArchive(sources: BenchmarkSource[]): Archive {
  const out: Archive = { runs: [], splits: [], skipped: [] }
  for (const src of sources) {
    const data: unknown = src.data
    if (src.id === 'calibrated_comparison') {
      if (!isObj(data)) { out.skipped.push(src.id); continue }
      for (const [dataset, v] of Object.entries(data)) {
        const line = parseSplit(dataset, v)
        if (line) out.splits.push(line); else out.skipped.push(`${src.id}/${dataset}`)
      }
      continue
    }
    if (!Array.isArray(data)) { out.skipped.push(src.id); continue }
    (data as unknown[]).forEach((item, i) => {
      const run = parseRun(item, src.id)
      if (run) out.runs.push(run); else out.skipped.push(`${src.id}[${i}]`)
    })
  }
  return out
}
