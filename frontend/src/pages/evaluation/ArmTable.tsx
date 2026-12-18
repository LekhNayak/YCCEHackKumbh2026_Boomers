import type { MetricSummary } from '../../api/types'
import { armLabel, fmt } from '../../lib/format'

/** Selected first, Random arms in seed order, then Ridge-Linear and Perturbation-Mean; only arms present in the run. */
function orderArms(summary: MetricSummary): string[] {
  const present = Object.keys(summary.curves)
  const randoms = present.filter(a => a.startsWith('random:')).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
  return ['selected', ...randoms, 'ridge', 'mean'].filter(a => present.includes(a))
}

export function ArmTable({ summary, policy, complete, nRounds }: { summary: MetricSummary; policy?: string; complete: boolean; nRounds: number }) {
  return (
    <div className="eval-table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th className="eval-left">Arm</th>
            <th>ALC-AUC (rounds 1–10)</th>
            <th>Final (round 10)</th>
            <th>Average (rounds 1–10)</th>
          </tr>
        </thead>
        <tbody>
          {orderArms(summary).map(arm => (
            <tr key={arm}>
              <th scope="row" className="eval-left">{armLabel(arm, policy)}</th>
              <td>{fmt(summary.alc_auc[arm], 4)}</td>
              <td>{complete ? fmt(summary.final?.[arm], 4) : <span className="faint">n/a · after round {nRounds}</span>}</td>
              <td>{complete ? fmt(summary.average_rounds_1_10?.[arm], 4) : <span className="faint">n/a · after round {nRounds}</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
