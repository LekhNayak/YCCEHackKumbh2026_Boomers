import { LineChart } from '../../components/charts'
import type { Series } from '../../components/charts/types'
import type { Metric, MetricSummary } from '../../api/types'
import { armLabel, fmtSigned, metricMeta } from '../../lib/format'

const TOTAL = 11 // round 0 baseline plus rounds 1..10

const finite = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)

interface Props { metric: Metric; summary: MetricSummary; nRounds: number; policy?: string }

export function Stage2Chart({ metric, summary, nRounds, policy }: Props) {
  const meta = metricMeta(metric)
  const selected = summary.curves.selected ?? []
  const mean = summary.random_mean_curve
  const sd = summary.random_sd_curve
  const hasBand = sd.some(finite)
  const series: Series[] = [
    { id: 'selected', label: armLabel('selected', policy), color: 'var(--c-selected)', values: selected },
    {
      id: 'random', label: 'Random mean', color: 'var(--c-random)', values: mean,
      ...(hasBand ? {
        band: {
          lo: mean.map((m, i) => (finite(m) && finite(sd[i]) ? m - (sd[i] as number) : null)),
          hi: mean.map((m, i) => (finite(m) && finite(sd[i]) ? m + (sd[i] as number) : null)),
        },
      } : {}),
    },
    { id: 'ridge', label: armLabel('ridge'), color: 'var(--c-ridge)', dash: '4 4', values: summary.curves.ridge ?? [] },
    { id: 'mean', label: armLabel('mean'), color: 'var(--c-mean)', dash: '1 3', values: summary.curves.mean ?? [] },
  ]
  const footer = (i: number): string | null => {
    const s = selected[i] ?? null
    const r = mean[i] ?? null
    return finite(s) && finite(r) ? `Selected − Random: ${fmtSigned(s - r, 4)}` : null
  }
  return (
    <LineChart
      series={series}
      total={TOTAL}
      visible={Math.min(nRounds, TOTAL - 1) + 1}
      digits={4}
      yLabel={meta.label}
      higherIsBetter={meta.higherIsBetter}
      marker={Math.min(nRounds, TOTAL - 1)}
      tooltipFooter={footer}
      caption={`${meta.label} by round: the selected policy, the Random mean with its SD band when available, Ridge-Linear and Perturbation-Mean.`}
    />
  )
}
