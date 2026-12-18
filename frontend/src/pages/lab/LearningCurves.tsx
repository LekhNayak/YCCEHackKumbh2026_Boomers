import { useState } from 'react'
import { Card, Empty, Segmented } from '../../components/ui'
import { LineChart, type Series } from '../../components/charts'
import { useSim } from '../../state/sim'
import type { Metric, ScoreRow, SimState } from '../../api/types'
import { armLabel, fmt, fmtSigned, METRICS, metricMeta, policyLabel } from '../../lib/format'
import './LearningCurves.css'

const isNum = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)
const numOrNull = (v: number | null | undefined): number | null => (isNum(v) ? v : null)

function valuesOf(rows: ScoreRow[] | undefined, metric: Metric): (number | null)[] | undefined {
  return rows?.map(r => numOrNull(r[metric]))
}

function randomArmsOf(state: SimState): string[] {
  return state.random_arms ?? Object.keys(state.curves ?? {}).filter(a => a.startsWith('random:'))
}

function randomLabel(k: number) {
  if (k > 1) return `Random (${k} seeds)`
  return k === 1 ? 'Random (1 seed)' : 'Random'
}

export function LearningCurves() {
  const { state, shown, mode, stage, traceRound, total } = useSim()
  const [metric, setMetric] = useState<Metric>('pds')
  const meta = metricMeta(metric)
  const title = (
    <span className="learning-curves-title">
      Learning curves
      {mode === 'replay' && <span className="chip warn">REPLAY</span>}
    </span>
  )
  const head = (
    <div className="learning-curves-head">
      <Segmented value={metric} onChange={setMetric} options={METRICS.map(m => ({ value: m.key, label: m.short }))} />
      <span className="xs muted">{meta.higherIsBetter ? 'higher is better' : 'lower is better'}</span>
      {meta.proxy && <span className="chip outline" title={meta.note}>proxy</span>}
    </div>
  )

  if (!state || mode === 'idle' || !state.curves) {
    return (
      <Card title="Learning curves" tour="learning-curves">
        {head}
        <Empty title="Curves appear after the first round" />
      </Card>
    )
  }

  const summary = state.comparison?.metrics[metric]
  if (!summary) {
    return (
      <Card title={title} tour="learning-curves">
        {head}
        <Empty title="not defined for this run" />
      </Card>
    )
  }

  const x = stage === 'evaluate' ? traceRound : shown
  const k = randomArmsOf(state).length
  const selected = valuesOf(state.curves.selected, metric)
  const random = summary.random_mean_curve.map(numOrNull)
  const sd = summary.random_sd_curve.map(numOrNull)
  const hasBand = sd.some(isNum)
  const bandAt = (f: (m: number, s: number) => number) => random.map((m, i) => {
    const s = sd[i]
    return m !== null && isNum(s) ? f(m, s) : null
  })
  const band = hasBand ? { lo: bandAt((m, s) => m - s), hi: bandAt((m, s) => m + s) } : undefined

  const series: Series[] = []
  if (selected) series.push({ id: 'selected', label: state.config?.policy ? policyLabel(state.config.policy) : 'Selected policy', color: 'var(--c-selected)', values: selected, width: 2.5 })
  series.push({ id: 'random', label: randomLabel(k), color: 'var(--c-random)', values: random, band })
  const ridge = valuesOf(state.curves.ridge, metric)
  if (ridge) series.push({ id: 'ridge', label: armLabel('ridge'), color: 'var(--c-ridge)', dash: '5 4', values: ridge })
  const mean = valuesOf(state.curves.mean, metric)
  if (mean) series.push({ id: 'mean', label: armLabel('mean'), color: 'var(--c-mean)', dash: '2 4', values: mean })

  const sv = selected?.[x] ?? null
  const rv = random[x] ?? null
  const gap = isNum(sv) && isNum(rv) ? sv - rv : null
  const initial = state.fixed?.initial

  return (
    <Card title={title} tour="learning-curves" className="learning-curves">
      {head}
      <LineChart
        series={series}
        total={total + 1}
        visible={x + 1}
        marker={x}
        yLabel={meta.label}
        higherIsBetter={meta.higherIsBetter}
        caption={`${meta.label} after each round for the selected policy, the Random mean${hasBand ? ' with its SD band' : ''}, and the Ridge-Linear and Perturbation-Mean baselines. Round 0 is the baseline.`}
        tooltipFooter={i => {
          const s = selected?.[i] ?? null
          const r = random[i] ?? null
          if (!isNum(s) || !isNum(r)) return null
          return `Selected − Random: ${fmtSigned(s - r)}${meta.higherIsBetter ? '' : ' (negative is better)'}`
        }}
      />
      <div className="xs" aria-live="polite">
        <span className="tnum">Round {x}: selected {fmt(sv)} · Random {fmt(rv)} · gap {gap === null ? 'n/a' : fmtSigned(gap)}</span>
      </div>
      {!hasBand && <p className="xs muted">Random SD: n/a{k <= 1 ? ' (one Random seed)' : ''}</p>}
      {x === 0 && (
        <p className="xs muted">Round 0: {initial !== undefined ? `${initial} labels, ` : ''}before any acquisition</p>
      )}
    </Card>
  )
}
