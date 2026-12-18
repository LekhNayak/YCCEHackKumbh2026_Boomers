import type { PredictionRun } from '../../api/types'
import { Card, Empty } from '../../components/ui'
import { fmt, fmtSigned } from '../../lib/format'
import { ensembleRows, memberColour, memberKeys, memberLabel, membersAreMixture } from './explorerData'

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
  // Two members, whatever they are called. A mixture ("mlp" + "kernel") averages to the
  // prediction; an additive decomposition ("transfer_anchor" + "context_kernel") does not,
  // so the final bar is labelled and captioned differently for the two cases.
  const keys = memberKeys(run)
  const parts = keys.map(k => run.members[k])
  const mixture = membersAreMixture(run)
  const title = mixture ? 'Ensemble decomposition' : 'Model decomposition'
  if (run.members_unavailable_reason || parts.length < 2 || parts.some(m => !m)) {
    return (
      <Card title={title} tour="ensemble-card">
        <Empty title={run.members_unavailable_reason ?? 'This model has no separate members'} />
      </Card>
    )
  }

  const genes = ensembleRows(run, rows)
  const finalLabel = mixture ? 'Final ensemble' : 'Final prediction'
  const series: Series[] = [
    { label: memberLabel(keys[0]), cls: 'predict-ens-mlp', values: parts[0].values },
    { label: memberLabel(keys[1]), cls: 'predict-ens-kernel', values: parts[1].values },
    { label: finalLabel, cls: 'predict-ens-final', values: run.final_values },
  ]
  const maxAbs = Math.max(0, ...genes.flatMap(g => series.map(s => Math.abs(s.values[g])))) || 1
  const scale = PLOT_W / 2 / maxAbs
  const height = PLOT_TOP + genes.length * ROW_H + 6

  const weights = Object.entries(run.weights ?? run.metadata.weights ?? {}).filter(([, w]) => w > 0)
  const total = weights.reduce((s, [, w]) => s + w, 0)
  const correction = run.correction ?? run.metadata.correction

  return (
    <Card title={title} tour="ensemble-card">
      {!mixture && (
        <p className="xs muted">
          {memberLabel(keys[0])} and {memberLabel(keys[1])} are an additive decomposition, not a
          mixture: they do not average to the final prediction. Their disagreement is a signal,
          not an ensemble variance.
        </p>
      )}
      {mixture && total > 0 && (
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
        aria-label={`Per-gene predicted shift from ${series.map(x => x.label).join(', ')}, on one zero-centred scale`}>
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
        <span><i className="predict-sw predict-sw-mlp" /> {series[0].label}</span>
        <span><i className="predict-sw predict-sw-kernel" /> {series[1].label}</span>
        <span><i className="predict-sw predict-sw-final" /> {finalLabel}</span>
        <span className="faint">Zero line = no predicted shift; one shared scale.</span>
      </div>

      <div className="predict-stats">
        {keys.map((k, i) => (
          <StatTile key={k} label={memberLabel(k)} l2={parts[i].l2} mean={parts[i].mean_abs}
            cos={parts[i].cosine_to_final} />
        ))}
        <StatTile label="Final" l2={run.final.l2} mean={run.final.mean_abs} />
      </div>
    </Card>
  )
}
