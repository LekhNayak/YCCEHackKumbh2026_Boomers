import { Stat } from '../../components/ui'
import type { Metric, MetricSummary } from '../../api/types'
import { fmt, fmtSigned, metricMeta } from '../../lib/format'

const finite = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)

interface Props {
  metric: Metric; summary: MetricSummary; pds: MetricSummary | undefined
  complete: boolean; randomSeeds: number
}

export function GapTiles({ metric, summary, pds, complete, randomSeeds }: Props) {
  const meta = metricMeta(metric)
  const sel = summary.alc_auc.selected
  const rmean = summary.random_auc_mean ?? null
  const rsd = summary.random_auc_sd ?? null
  const diff = finite(sel) && finite(rmean) ? sel - rmean : null
  // The service supplies the PDS gain fields; other metrics use the same formula from the ALC-AUC values.
  const gap = meta.key === 'pds' && finite(summary.pds_gain_auc_absolute) ? summary.pds_gain_auc_absolute : diff
  const rel = meta.key === 'pds' && finite(summary.pds_gain_auc_relative)
    ? summary.pds_gain_auc_relative
    : gap !== null && rmean !== null && rmean !== 0 ? gap / Math.abs(rmean) : null

  const pdsFinal = pds?.final?.selected
  const pdsRandomLast = pds?.random_mean_curve[(pds?.random_mean_curve.length ?? 0) - 1]
  const finalGap = complete && finite(pdsFinal) && finite(pdsRandomLast) ? pdsFinal - pdsRandomLast : null

  const withinNoise = rsd === null || (gap !== null && Math.abs(gap) < rsd)

  return (
    <>
      <div className="eval-tiles">
        <Stat label="Selected − Random ALC-AUC" value={fmtSigned(gap, 4)}
          sub={meta.higherIsBetter ? 'Higher is better' : 'Lower MAE is better'} />
        <Stat label="Relative gain" value={rel === null ? 'n/a' : `${fmtSigned(rel * 100, 2)}%`} sub="Gap ÷ |Random ALC-AUC|" />
        <Stat label="Random ALC-AUC mean ± SD" value={`${fmt(rmean, 4)} ± ${fmt(rsd, 4)}`}
          sub={`Random seeds: ${randomSeeds}${rsd === null ? ' · SD: n/a (one Random seed)' : ''}`} />
        <Stat label="Final PDS gap vs Random" value={fmtSigned(finalGap, 4)}
          sub={complete ? 'Round 10, selected − Random mean' : 'Available at round 10'} />
      </div>
      {withinNoise && (
        <p className="xs muted">The gap is within Random seed variation (or SD is unavailable); this is not evidence of a win.</p>
      )}
    </>
  )
}
