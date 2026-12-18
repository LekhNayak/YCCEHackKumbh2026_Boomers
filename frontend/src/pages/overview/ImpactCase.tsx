import { useMemo, useState } from 'react'
import { ArrowRight, FlaskConical, Target, TrendingDown } from 'lucide-react'
import { Card, Notice } from '../../components/ui'
import { fmt, fmtSigned, modelLabel } from '../../lib/format'
import { useApp } from '../../state/app'
import { bestModel } from '../predict/explorerData'
import { useSim } from '../../state/sim'

const inr = (v: number) => `₹${Math.round(v).toLocaleString('en-IN')}`
const PRESETS = [{ label: 'Conservative', pct: 5 }, { label: 'Target', pct: 15 }, { label: 'Optimistic', pct: 30 }]

/** The business case. Savings are a scenario the user controls, never presented as a measurement. */
export function ImpactCase() {
  const { config, line, evaluations, stage1 } = useApp()
  const { state } = useSim()
  const fixed = state?.fixed ?? { initial: 300, batch: 20, rounds: 10 }
  const planned = fixed.initial + fixed.batch * fixed.rounds        // labelled targets per screen in this protocol
  const library = state?.partition?.total
  const [cost, setCost] = useState(20000)
  const [screens, setScreens] = useState(4)
  const [pct, setPct] = useState(5)

  const money = useMemo(() => {
    const avoided = (planned * pct) / 100
    return { avoided, perScreen: avoided * cost, yearly: avoided * cost * screens }
  }, [planned, pct, cost, screens])

  const ev = evaluations[`${line}:${stage1.name ?? bestModel(config, line)}`]
    ?? Object.values(evaluations).find(e => e.cell_line === line)
  const cmp = state?.comparison
  const gain = cmp?.pds_gain_auc_absolute
  const sd = cmp?.random_auc_sd

  return (
    <Card title="Why it matters" icon={TrendingDown} aside={<span className="chip outline">Business case</span>} tour="impact">
      <div className="impact">
        <div className="impact-story">
          <h2 className="impact-head">Test the right 500 targets, not a random 500.</h2>
          <p className="muted">Every wet-lab perturbation costs money and time, and a screen can only afford a few hundred of thousands of candidates. The Virtual Cell decides which ones are worth running.</p>
          <ol className="impact-steps">
            <li><span className="impact-ico"><Target size={16} /></span><div><b>Predict</b><span>Stage 1 estimates how a knockdown shifts the cell before any experiment{ev ? `, discriminating perturbations at PDS ${fmt(ev.scores.full.pds_cosine)} (0.5 = chance)` : ''}.</span></div></li>
            <li><span className="impact-ico"><FlaskConical size={16} /></span><div><b>Choose</b><span>Stage 2 picks the next 20 targets to measure, with a recorded reason for each, over {fixed.rounds} rounds.</span></div></li>
            <li><span className="impact-ico"><ArrowRight size={16} /></span><div><b>Validate</b><span>The ranked shortlist goes to the wet lab. This product narrows what to test; a real experiment confirms it.</span></div></li>
          </ol>
          <div className="impact-funnel" aria-label="From candidates to a validated shortlist">
            <div><b className="tnum">{library ? library.toLocaleString('en-IN') : '2,000+'}</b><span>candidate targets in the {line} panel</span></div>
            <ArrowRight size={14} aria-hidden />
            <div><b className="tnum">{planned}</b><span>labelled by active learning ({fixed.initial} + {fixed.batch * fixed.rounds})</span></div>
            <ArrowRight size={14} aria-hidden />
            <div><b>Shortlist</b><span>sent to wet-lab validation</span></div>
          </div>
        </div>

        <div className="impact-calc">
          <div className="label-micro">Savings estimator · scenario, not a measurement</div>
          <div className="impact-presets" role="group" aria-label="Share of experiments avoided">
            {PRESETS.map(p => (
              <button key={p.pct} type="button" className={`impact-preset ${pct === p.pct ? 'on' : ''}`} onClick={() => setPct(p.pct)}>
                <b>{p.pct}%</b><span>{p.label}</span>
              </button>
            ))}
          </div>
          <label className="impact-field">
            <span>Experiments avoided: <b className="tnum">{pct}%</b> of {planned} per screen</span>
            <input type="range" min={0} max={40} step={1} value={pct} onChange={e => setPct(+e.target.value)} />
          </label>
          <div className="impact-inputs">
            <label><span>Cost per perturbation (₹)</span><input className="field" type="number" min={0} step={1000} value={cost} onChange={e => setCost(Math.max(0, +e.target.value))} /></label>
            <label><span>Screens per year</span><input className="field" type="number" min={1} step={1} value={screens} onChange={e => setScreens(Math.max(1, +e.target.value))} /></label>
          </div>
          <div className="impact-result" aria-live="polite">
            <div><span className="label-micro">Per screen</span><b className="tnum">{inr(money.perScreen)}</b><span className="xs muted">{Math.round(money.avoided)} fewer experiments</span></div>
            <div><span className="label-micro">Per year</span><b className="tnum">{inr(money.yearly)}</b><span className="xs muted">{screens} screens</span></div>
          </div>
          <p className="xs faint">Savings = {planned} × {pct}% × cost × screens. The cost per perturbation is an assumption: replace it with your lab's quote.</p>
        </div>
      </div>

      <div className="impact-evidence">
        <div className="label-micro">What we have actually measured</div>
        <ul>
          <li>Stage 1: {ev ? <>PDS <b>{fmt(ev.scores.full.pds_cosine)}</b> against <b>{fmt(ev.scores.mean.pds_cosine)}</b> for Perturbation-Mean and <b>{fmt(ev.scores.ridge.pds_cosine)}</b> for Ridge-Linear ({modelLabel(ev.model)}, held-out development targets).</> : <>not computed yet. Run the Stage 1 scores below.</>}</li>
          <li>Stage 2: {cmp && gain !== undefined && gain !== null ? <>this run's ALC-AUC gain over Random is <b>{fmtSigned(gain, 4)}</b>{sd !== null && sd !== undefined && Math.abs(gain) < sd ? ', within Random seed variation.' : '.'}</> : <>no run yet. Open the Active Learning Lab.</>}</li>
        </ul>
        <Notice>The share of experiments avoided is what a lab would need to confirm. Our archived benchmarks show the active-learning gain over Random is small and varies by split, so the conservative scenario is the honest starting point.</Notice>
      </div>
    </Card>
  )
}
