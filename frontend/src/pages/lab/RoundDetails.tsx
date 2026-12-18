import { useEffect } from 'react'
import { Card, Empty, Loading, Notice } from '../../components/ui'
import { useSim } from '../../state/sim'
import type { RoundDetail } from '../../api/types'
import { fmt, fmtSigned, isExploration, METRICS } from '../../lib/format'
import './RoundDetails.css'

const isNum = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)

const DIAGNOSTICS: { key: string; label: string; meaning: string }[] = [
  { key: 'mean_distance', label: 'Mean distance to labelled set', meaning: 'Average coverage distance of the picked targets.' },
  { key: 'symbol_match_rate', label: 'Target-name match rate', meaning: 'Share of picks matched in the coverage graph.' },
  { key: 'random_slots', label: 'Exploration slots', meaning: 'Picks drawn uniformly at random this round.' },
  { key: 'mean_pool_signal', label: 'Mean pool signal', meaning: 'Average uncertainty signal over the candidate pool.' },
  { key: 'rule', label: 'Acquisition rule', meaning: 'The greedy policy used for the non-exploration picks.' },
]

function diagText(v: string | number | boolean | null | undefined): string {
  if (v === null || v === undefined) return 'not recorded'
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : fmt(v, 3)
  if (typeof v === 'boolean') return v ? 'yes' : 'no'
  return v
}

function BudgetLine({ detail, n, initial, batch, refit }: {
  detail: RoundDetail; n: number; initial?: number; batch?: number; refit: boolean
}) {
  const formula = initial !== undefined && batch !== undefined ? `${initial}+${batch}·${n} = ${detail.labelled}` : `${detail.labelled}`
  return (
    <p className="round-details-budget tnum">
      Labelled {formula} · acquired {detail.newly_labelled} · model update: {refit ? 'refit complete' : 'refit pending'}
    </p>
  )
}

function ScoreTable({ detail, n }: { detail: RoundDetail; n: number }) {
  const { before, after, random_after, selected_minus_random } = detail.scores
  return (
    <div className="round-details-table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th>Metric</th>
            <th title={`Selected policy before round ${n}, after round ${n - 1}`}>Before</th>
            <th title={`Selected policy after round ${n}`}>After</th>
            <th>Change</th>
            <th title="Mean of the Random arms after this round">Random</th>
            <th title="Selected minus Random, after this round">Sel − Random</th>
          </tr>
        </thead>
        <tbody>
          {METRICS.map(m => {
            const a = after[m.key]
            const b = before[m.key]
            const change = isNum(a) && isNum(b) ? a - b : null
            const arrow = change === null || change === 0 ? '' : change > 0 ? '↑ ' : '↓ '
            return (
              <tr key={m.key}>
                <td>
                  {m.short}
                  <span className="dir">{m.higherIsBetter ? 'higher is better' : 'lower is better'}</span>
                </td>
                <td className="tnum">{fmt(b)}</td>
                <td className="tnum">{fmt(a)}</td>
                <td className="tnum">{change === null ? 'n/a' : `${arrow}${fmtSigned(change)}`}</td>
                <td className="tnum">{fmt(random_after[m.key])}</td>
                <td className="tnum">{fmtSigned(selected_minus_random[m.key])}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export function RoundDetails() {
  const { state, shown, stage, traceRound, selectedRound, details, loadDetail, error } = useSim()
  // While the backend computes, the round in flight is traceRound; otherwise follow the selection.
  const n = stage === 'computing' ? traceRound : (selectedRound ?? (traceRound || shown))
  const detail = n > 0 ? details[n] : undefined

  useEffect(() => {
    if (n > 0 && stage !== 'computing' && !details[n] && state && n <= state.status.round) void loadDetail(n)
  }, [n, stage, details, state, loadDetail])

  const title = n > 0 ? `Round ${n} · details` : 'Round details'
  let body
  if (n <= 0) {
    body = <Empty title="Round details appear after the first round" />
  } else if (stage === 'computing' || !detail) {
    body = error
      ? <Notice tone="bad">{error}</Notice>
      : <Loading label={stage === 'computing' ? 'Backend is choosing this batch…' : `Loading round ${n} details…`} />
  } else {
    const refit = (state?.rounds ?? []).some(r => r.round === n)
    const greedy = detail.batch.filter(t => !isExploration(t.reason)).length
    const explore = detail.batch.length - greedy
    const k = detail.scores.n_random_arms
    body = (
      <div className="round-details-body">
        <div className="round-details-cols">
          <div className="round-details-col">
            <BudgetLine detail={detail} n={n} initial={state?.fixed?.initial} batch={state?.fixed?.batch} refit={refit} />
            <ScoreTable detail={detail} n={n} />
            {k > 1 && <p className="xs muted">Random = mean of {k} arms</p>}
          </div>
          <div className="round-details-col">
            <dl className="round-details-kv">
              <div>
                <dt>Greedy picks</dt>
                <dd className="tnum">{detail.batch.length ? greedy : 'not recorded'}</dd>
              </div>
              <div>
                <dt>Exploration picks</dt>
                <dd className="tnum">{detail.batch.length ? explore : 'not recorded'}</dd>
              </div>
              {DIAGNOSTICS.map(d => (
                <div key={d.key} className="round-details-diag">
                  <dt>{d.label}</dt>
                  <dd className="tnum">{diagText(detail.diagnostics[d.key])}</dd>
                  <small className="xs muted">{d.meaning}</small>
                </div>
              ))}
            </dl>
          </div>
        </div>
        <p className="xs muted round-details-note">Differences between arms are small; one round is not evidence of a win.</p>
      </div>
    )
  }

  return <Card title={title} tour="round-details" className="round-details">{body}</Card>
}
