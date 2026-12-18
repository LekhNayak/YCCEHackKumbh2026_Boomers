import type { SignalStat, Stage1Uncertainty } from '../../api/types'
import { Plus } from 'lucide-react'
import { Notice } from '../../components/ui'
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

const HINTS: Record<string, string> = {
  bootstrap_sd: 'How much predictions move across bootstrap resamples of the training data',
  mlp_sd: 'How much the ensemble members disagree with each other',
  mc_dropout_sd: 'How much the prediction moves with dropout left on',
  family_gap: 'How far apart the model families (kernel vs network) land',
  distance: 'How far this target sits from the training rows',
  magnitude: 'How large the predicted shift is',
}

const shortPct = (p: number | null) => (p === null || !Number.isFinite(p) ? 'n/a' : `above ${Math.round(p)}% of targets`)

function SignalRow({ id, label, stat, n }: { id: string; label: string; stat: SignalStat; n: number }) {
  return (
    <div className="tile unc-signal" title={`${HINTS[id] ?? label}. ${pctText(stat.percentile, n)}.`}>
      <div className="label-micro">{label}</div>
      <div className="unc-signal-val tnum">{fmt(stat.value, 4)}</div>
      <Strip
        min={stat.min}
        max={stat.max}
        quantiles={stat.quantiles}
        value={stat.value}
        caption={`${label}: ${fmt(stat.value, 4)}, range ${fmt(stat.min, 4)} to ${fmt(stat.max, 4)}`}
      />
      <div className="xs muted">{shortPct(stat.percentile)}</div>
    </div>
  )
}

/** An empty, labelled place for a future uncertainty view. Shows no data on purpose. */
function Slot({ label, className = '' }: { label: string; className?: string }) {
  return <div className={`unc-slot ${className}`} aria-hidden><Plus size={16} /><span>{label}</span></div>
}

export function Stage1Readout({ data }: { data: Stage1Uncertainty }) {
  const est = data.estimated_absolute_error
  const signals = SIGNALS.flatMap(s => {
    const stat = data.signals[s.key]
    return stat ? [{ ...s, stat }] : []
  })
  return (
    <div className="stack unc-readout">
      {est ? (
        <div className="tile unc-hero">
          <div className="unc-hero-top">
            <div>
              <div className="label-micro">Estimated error</div>
              <div className="big-num">{fmt(est.value, 4)}</div>
              <div className="xs muted">expected size of the mistake, in delta units</div>
            </div>
            <span className="chip" title={pctText(est.percentile, data.population_size)}>{shortPct(est.percentile)}</span>
          </div>
          <Strip
            min={est.min}
            max={est.max}
            quantiles={est.quantiles}
            value={est.value}
            caption={`Estimated absolute error ${fmt(est.value, 4)} within the development population`}
          />
        </div>
      ) : (
        <Notice>Uncertainty is not available for this model</Notice>
      )}
      {signals.length > 0 && (
        <div className="stack">
          <div className="label-micro" title="Each signal is on its own scale; they are not averaged or combined">Raw signals · separate scales</div>
          <div className="unc-signals">
            {signals.map(s => <SignalRow key={s.key} id={s.key} label={s.label} stat={s.stat} n={data.population_size} />)}
            {signals.length % 2 === 1 && <Slot label="Next signal" />}
          </div>
        </div>
      )}
      <Slot label="More uncertainty views go here" className="unc-slot-grow" />
    </div>
  )
}
