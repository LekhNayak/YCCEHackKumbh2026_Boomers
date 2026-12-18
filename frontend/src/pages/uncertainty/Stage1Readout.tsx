import type { SignalStat, Stage1Uncertainty } from '../../api/types'
import { Notice, Stat } from '../../components/ui'
import { fmt } from '../../lib/format'
import { Strip } from './Strip'

export const SIGNALS: { key: string; label: string }[] = [
  { key: 'bootstrap_sd', label: 'Bootstrap SD' },
  { key: 'mlp_sd', label: 'Model spread' },
  { key: 'mc_dropout_sd', label: 'MC-dropout SD' },
  { key: 'family_gap', label: 'Family disagreement' },
  { key: 'distance', label: 'Distance to training rows' },
  { key: 'magnitude', label: 'Predicted magnitude' },
]

export const pctText = (p: number | null, n: number) =>
  p === null || !Number.isFinite(p) ? 'Percentile n/a' : `higher than ${Math.round(p)}% of the ${n} development targets`

function SignalRow({ label, stat, n }: { label: string; stat: SignalStat; n: number }) {
  return (
    <div className="unc-signal">
      <div className="unc-signal-head">
        <span>{label}</span>
        <span className="tnum">{fmt(stat.value, 4)}</span>
      </div>
      <Strip
        min={stat.min}
        max={stat.max}
        quantiles={stat.quantiles}
        value={stat.value}
        caption={`${label}: ${fmt(stat.value, 4)}, range ${fmt(stat.min, 4)} to ${fmt(stat.max, 4)}`}
      />
      <div className="xs muted">{pctText(stat.percentile, n)}</div>
    </div>
  )
}

export function Stage1Readout({ data }: { data: Stage1Uncertainty }) {
  const est = data.estimated_absolute_error
  const signals = SIGNALS.flatMap(s => {
    const stat = data.signals[s.key]
    return stat ? [{ ...s, stat }] : []
  })
  return (
    <div className="stack">
      {est ? (
        <div className="stack">
          <Stat
            label="Estimated absolute error"
            value={fmt(est.value, 4)}
            sub="estimated mean absolute error of this row's predicted shift, in delta units"
          />
          <Strip
            min={est.min}
            max={est.max}
            quantiles={est.quantiles}
            value={est.value}
            caption={`Estimated absolute error ${fmt(est.value, 4)} within the development population`}
          />
          <div className="xs muted">{pctText(est.percentile, data.population_size)}</div>
        </div>
      ) : (
        <Notice>Uncertainty is not available for this model</Notice>
      )}
      {signals.length > 0 && (
        <div className="stack">
          <div className="label-micro">Raw signals, each on its own scale: they are not averaged or combined</div>
          <div className="unc-signals">
            {signals.map(s => <SignalRow key={s.key} label={s.label} stat={s.stat} n={data.population_size} />)}
          </div>
        </div>
      )}
    </div>
  )
}
