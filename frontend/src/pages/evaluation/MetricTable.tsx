import type { ScoreSet } from '../../api/types'
import { fmt } from '../../lib/format'

export interface TableRow { key: string; label: string; score: ScoreSet }

type Dir = 'up' | 'down' | null
const COLUMNS: { key: string; label: string; dir: Dir; tip: string }[] = [
  { key: 'pds_cosine', label: 'PDS cosine', dir: 'up', tip: 'cell-eval2 compatible. 0.5 = chance, 1.0 = perfect' },
  { key: 'pds_l1', label: 'PDS L1', dir: 'up', tip: 'Perturbation discrimination score with L1 distance' },
  { key: 'mae', label: 'MAE', dir: 'down', tip: 'Mean absolute error of the predicted delta' },
  { key: 'des_overlap_proxy', label: 'DES overlap (proxy)', dir: 'up', tip: 'Overlap proxy, not the official DES' },
  { key: 'des_offtarget_proxy', label: 'Off-target overlap (proxy)', dir: 'up', tip: 'Overlap proxy excluding the perturbed gene' },
  { key: 'direction_at_de_proxy', label: 'Sign agreement (proxy)', dir: 'up', tip: 'Sign agreement at observed significant genes (proxy)' },
  { key: 'delta_pearson_degs_proxy', label: 'Δ Pearson (proxy)', dir: 'up', tip: 'Pearson on observed significant genes (proxy)' },
  { key: 'dispersion_ratio', label: 'Dispersion ratio', dir: null, tip: 'Information only. Near 0 means almost the same output for every target' },
]

/** Best value per directed column; ties are all bolded, nulls never win. */
function bestByColumn(rows: TableRow[]): Record<string, number | null> {
  const out: Record<string, number | null> = {}
  for (const c of COLUMNS) {
    const vals = rows.map(r => r.score[c.key] ?? null).filter((v): v is number => v !== null)
    out[c.key] = c.dir === null || vals.length === 0 ? null : c.dir === 'up' ? Math.max(...vals) : Math.min(...vals)
  }
  return out
}

export function MetricTable({ rows }: { rows: TableRow[] }) {
  const best = bestByColumn(rows)
  return (
    <div className="eval-table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th className="eval-left">Model</th>
            {COLUMNS.map(c => (
              <th key={c.key} title={c.tip}>
                {c.label}
                {c.dir && <span className="dir" aria-label={c.dir === 'up' ? 'higher is better' : 'lower is better'}>{c.dir === 'up' ? ' ↑' : ' ↓'}</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(r => (
            <tr key={r.key}>
              <th scope="row" className="eval-left">{r.label}</th>
              {COLUMNS.map(c => {
                const v = r.score[c.key] ?? null
                const isBest = v !== null && best[c.key] === v
                return <td key={c.key} className={isBest ? 'best' : undefined}>{fmt(v, 3)}</td>
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
