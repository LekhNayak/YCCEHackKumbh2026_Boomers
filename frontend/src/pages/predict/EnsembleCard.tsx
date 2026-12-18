import type { PredictionRun } from '../../api/types'
import { Card, Empty } from '../../components/ui'
import { fmt, fmtSigned } from '../../lib/format'
import { ensembleRows, memberColour, memberLabel } from './explorerData'

const ZERO_X = 334
const PLOT_W = 214
const ROW_H = 38
const PLOT_TOP = 6
const BAR_H = 7
const BAR_GAP = 2

interface Series { label: string; cls: string; values: number[] }

function StatTile({ label, l2, mean, cos }: { label: string; l2: number; mean: number; cos?: number | null }) {
  return (
    <div className="tile predict-stat">
      <span className="label-micro">{label}</span>
      <span className="xs">L2 {fmt(l2)}</span>
      <span className="xs">mean |Δ| {fmt(mean)}</span>
      {cos !== undefined && <span className="xs">cosine to final {fmt(cos, 2)}</span>}
    </div>
  )
}

export function EnsembleCard({ run, rows }: { run: PredictionRun; rows: number[] }) {
  const mlp = run.members.mlp
  const kernel = run.members.kernel
  if (run.members_unavailable_reason || !mlp || !kernel) {
    return (
      <Card title="Ensemble decomposition" tour="ensemble-card">
        <Empty title={run.members_unavailable_reason ?? 'This model has no separate ensemble members'} />
      </Card>
    )
  }

  const genes = ensembleRows(run, rows)
  const series: Series[] = [
    { label: 'MLP', cls: 'predict-ens-mlp', values: mlp.values },
    { label: 'Kernel Ridge', cls: 'predict-ens-kernel', values: kernel.values },
    { label: 'Final ensemble', cls: 'predict-ens-final', values: run.final_values },
  ]
  const maxAbs = Math.max(0, ...genes.flatMap(g => series.map(s => Math.abs(s.values[g])))) || 1
  const scale = PLOT_W / 2 / maxAbs
  const height = PLOT_TOP + genes.length * ROW_H + 6

  const weights = Object.entries(run.weights ?? run.metadata.weights ?? {}).filter(([, w]) => w > 0)
  const total = weights.reduce((s, [, w]) => s + w, 0)
  const correction = run.correction ?? run.metadata.correction

  return (
    <Card title="Ensemble decomposition" tour="ensemble-card">
      {total > 0 && (
        <div className="stack">
          <div className="predict-weights" role="img" aria-label={weights.map(([n, w]) => `${memberLabel(n)} ${Math.round(w * 100)}%`).join(', ')}>
            {weights.map(([n, w]) => (
              <span key={n} style={{ width: `${(w / total) * 100}%`, background: memberColour(n) }} />
            ))}
          </div>
          <div className="hstack">
            {weights.map(([n, w]) => <span key={n} className="chip">{memberLabel(n)} {Math.round(w * 100)}%</span>)}
          </div>
          {correction && <p className="xs muted">Final = weighted members, then the {correction} output correction</p>}
        </div>
      )}

      <svg className="predict-ens-svg" viewBox={`0 0 560 ${height}`} role="img"
        aria-label="Per-gene predicted shift from the MLP member, the Kernel Ridge member and the final ensemble, on one zero-centred scale">
        <line x1={ZERO_X} x2={ZERO_X} y1={PLOT_TOP} y2={height - 6} className="predict-ens-axis" />
        {genes.map((g, row) => {
          const y0 = PLOT_TOP + row * ROW_H
          return (
            <g key={g}>
              <text x={0} y={y0 + ROW_H / 2 - 2} dominantBaseline="middle" className="predict-ens-label">{run.shifts[g].symbol}</text>
              {series.map((s, si) => {
                const v = s.values[g]
                const w = Math.abs(v) * scale
                const y = y0 + 4 + si * (BAR_H + BAR_GAP)
                return (
                  <rect
                    key={s.cls}
                    x={v >= 0 ? ZERO_X : ZERO_X - w}
                    y={y}
                    width={w}
                    height={BAR_H}
                    className={`predict-ens-bar ${s.cls}`}
                    style={{ transformOrigin: `${ZERO_X}px ${y + BAR_H / 2}px`, animationDelay: `${row * 60 + si * 40}ms` }}
                  >
                    <title>{`${run.shifts[g].symbol}, ${s.label}: ${fmtSigned(v)}`}</title>
                  </rect>
                )
              })}
            </g>
          )
        })}
      </svg>
      <div className="hstack predict-legend" aria-hidden>
        <span><i className="predict-sw predict-sw-mlp" /> MLP</span>
        <span><i className="predict-sw predict-sw-kernel" /> Kernel Ridge</span>
        <span><i className="predict-sw predict-sw-final" /> Final ensemble</span>
        <span className="faint">Zero line = no predicted shift; one shared scale.</span>
      </div>

      <div className="predict-stats">
        <StatTile label="MLP" l2={mlp.l2} mean={mlp.mean_abs} cos={mlp.cosine_to_final} />
        <StatTile label="Kernel Ridge" l2={kernel.l2} mean={kernel.mean_abs} cos={kernel.cosine_to_final} />
        <StatTile label="Final" l2={run.final.l2} mean={run.final.mean_abs} />
      </div>
    </Card>
  )
}
