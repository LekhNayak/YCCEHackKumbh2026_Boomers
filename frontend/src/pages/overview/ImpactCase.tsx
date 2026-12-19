import { useState } from 'react'
import { ArrowRight, FlaskConical, Target, TrendingDown } from 'lucide-react'
import { Card, Notice } from '../../components/ui'
import { fmt, fmtSigned, modelLabel } from '../../lib/format'
import { useApp } from '../../state/app'
import { bestModel } from '../predict/explorerData'
import { useSim } from '../../state/sim'
import { useCostAssumptions } from '../../state/costAssumptions'
import { dollars, fmtMoney, netAvoided } from '../evaluation/cost'

/** The business case. Savings are a scenario the user controls, never presented as a measurement. */
export function ImpactCase() {
  const { config, line, evaluations, stage1 } = useApp()
  const { state } = useSim()
  const fixed = state?.fixed ?? { initial: 300, batch: 20, rounds: 10 }
  const planned = fixed.initial + fixed.batch * fixed.rounds        // labelled targets per screen in this protocol
  const library = state?.partition?.total
  const { rate, setRate, validate, setValidate, rateValue, validatePct } = useCostAssumptions()
  const [screens, setScreens] = useState(4)
  const [targets, setTargets] = useState('')

  const ev = evaluations[`${line}:${stage1.name ?? bestModel(config, line)}`]
    ?? Object.values(evaluations).find(e => e.cell_line === line)
  // Same arithmetic as the Evaluation page: predicted targets minus the share still checked in the lab.
  const predicted = targets.trim() === '' ? (ev?.n ?? planned) : Math.max(0, Math.round(Number(targets)) || 0)
  const { checked, net } = netAvoided(predicted, validatePct)
  const perScreen = dollars(net, rateValue)
  const cmp = state?.comparison
  const gain = cmp?.pds_gain_auc_absolute
  const sd = cmp?.random_auc_sd

  return (
    <Card title="Why it matters" icon={TrendingDown} aside={<span className="chip outline">Business case</span>} tour="impact">
      <div className="impact">
        <div className="impact-story">
          <h2 className="impact-head">Test the right 500 targets, not a random 500.</h2>
          <p className="muted">A screen can only afford a few hundred of thousands of candidates. The Virtual Cell picks which to run.</p>
          <ol className="impact-steps">
            <li><span className="impact-ico"><Target size={16} /></span><div><b>Predict</b><span>Estimate each knockdown’s effect{ev ? ` · PDS ${fmt(ev.scores.full.pds_cosine)} (0.5 = chance)` : ''}.</span></div></li>
            <li><span className="impact-ico"><FlaskConical size={16} /></span><div><b>Choose</b><span>Pick the next {fixed.batch} targets, {fixed.rounds} rounds, with a reason each.</span></div></li>
            <li><span className="impact-ico"><ArrowRight size={16} /></span><div><b>Validate</b><span>The shortlist goes to the wet lab, which confirms it.</span></div></li>
          </ol>
          <div className="impact-funnel" aria-label="From candidates to a validated shortlist">
            <div><b className="tnum">{library ? library.toLocaleString('en-IN') : '2,000+'}</b><span>candidates ({line})</span></div>
            <ArrowRight size={14} aria-hidden />
            <div><b className="tnum">{planned}</b><span>labelled ({fixed.initial} + {fixed.batch * fixed.rounds})</span></div>
            <ArrowRight size={14} aria-hidden />
            <div><b>Shortlist</b><span>to the wet lab</span></div>
          </div>
        </div>

        <div className="impact-calc">
          <div className="label-micro">Savings estimator · net of lab validation</div>
          <div className="impact-inputs">
            <label><span>Targets predicted per screen</span><input className="field" type="number" min={0} step={1} placeholder={String(ev?.n ?? planned)} value={targets} onChange={e => setTargets(e.target.value)} /></label>
            <label><span>Validated in the lab (%)</span><input className="field" type="number" min={0} max={100} step={1} value={validate} onChange={e => setValidate(e.target.value)} /></label>
            <label><span>Cost per experiment ($)</span><input className="field" type="number" min={0} step={5} value={rate} onChange={e => setRate(e.target.value)} /></label>
            <label><span>Screens per year</span><input className="field" type="number" min={1} step={1} value={screens} onChange={e => setScreens(Math.max(1, +e.target.value))} /></label>
          </div>
          <div className="impact-result" aria-live="polite">
            <div><span className="label-micro">Per screen</span><b className="tnum">{fmtMoney(perScreen)}</b><span className="xs muted">{net} fewer experiments ({predicted} predicted − {checked} checked)</span></div>
            <div><span className="label-micro">Per year</span><b className="tnum">{fmtMoney(perScreen === null ? null : perScreen * screens)}</b><span className="xs muted">{screens} screens</span></div>
          </div>
          <p className="xs faint">
            Savings = (predicted − checked) × cost × screens. Defaults match the Evaluation page: {ev ? `${ev.n} held-out targets` : `${planned} labelled targets (run the Stage 1 scores for the held-out count)`}, $30 per perturbation is a published lower bound
            (<a href="https://www.biorxiv.org/content/10.1101/2023.12.12.571389v1.full" target="_blank" rel="noreferrer">Huang et al. 2023</a>). Use your lab's quote.
          </p>
        </div>
      </div>

      <div className="impact-evidence">
        <div className="label-micro">What we have actually measured</div>
        <ul>
          <li>Stage 1: {ev ? <>PDS <b>{fmt(ev.scores.full.pds_cosine)}</b> against <b>{fmt(ev.scores.mean.pds_cosine)}</b> for Perturbation-Mean and <b>{fmt(ev.scores.ridge.pds_cosine)}</b> for Ridge-Linear ({modelLabel(ev.model)}, held-out development targets).</> : <>not computed yet. Run the Stage 1 scores below.</>}</li>
          <li>Stage 2: {cmp && gain !== undefined && gain !== null ? <>this run's ALC-AUC gain over Random is <b>{fmtSigned(gain, 4)}</b>{sd !== null && sd !== undefined && Math.abs(gain) < sd ? ', within Random seed variation.' : '.'}</> : <>no run yet. Open the Active Learning Lab.</>}</li>
        </ul>
        <Notice>Archived benchmarks show the gain over Random is small and varies by split, so these savings come from Stage 1 predictions, not from Stage 2 label choice.</Notice>
      </div>
    </Card>
  )
}
