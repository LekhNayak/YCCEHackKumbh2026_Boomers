import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import { useApp } from '../../state/app'
import { useSim } from '../../state/sim'
import { Empty, Notice, Stat } from '../../components/ui'
import { fmt, fmtSigned, modelLabel, policyLabel } from '../../lib/format'
import { parseArchive, type SplitLine } from './archive'
import { dollars, fmtMoney, labelsSaved, maeReduction, netAvoided, withinNoise } from './cost'
import { useCostAssumptions } from '../../state/costAssumptions'
import { SectionHead } from './SectionHead'

const BASELINES = ['mean', 'ridge']
const pct = (v: number | null) => (v === null ? 'n/a' : `${fmtSigned(v * 100, 1)}%`)

function Stage1Cost({ rate, validatePct }: { rate: number | null; validatePct: number }) {
  const { line, evaluations } = useApp()
  const rows = Object.values(evaluations)
    .filter(e => e.cell_line === line && !BASELINES.includes(e.model))
    .sort((a, b) => b.scores.full.pds_cosine - a.scores.full.pds_cosine)
  const [best, second] = rows
  if (!best) {
    return (
      <Empty title={`No Stage 1 evaluation for ${line} yet`}>
        Run the development evaluation below, then this block fills in.
      </Empty>
    )
  }
  const f = best.scores.full
  const { checked, net } = netAvoided(best.n, validatePct)
  const vsMean = maeReduction(f.mae, best.scores.mean.mae)
  const vsRidge = maeReduction(f.mae, best.scores.ridge.mae)
  return (
    <>
      <div className="eval-tiles">
        <Stat label="Experiments avoided (net)" value={net.toLocaleString('en-US')}
          sub={`${best.n} predicted by ${modelLabel(best.model)} − ${checked} spot-checked in the lab`} />
        <Stat label="Lab cost avoided (net)" value={fmtMoney(dollars(net, rate))}
          sub={rate === null ? 'Enter a cost per experiment above' : `${net} × ${fmtMoney(rate)} · gross ${fmtMoney(dollars(best.n, rate))}`} />
        <Stat label="PDS vs chance" value={fmt(f.pds_cosine)} sub={`0.5 is chance · Mean baseline ${fmt(best.scores.mean.pds_cosine)}`} />
        <Stat label="MAE vs baselines" value={pct(vsMean)} sub={`lower than Perturbation-Mean · ${pct(vsRidge)} vs Ridge-Linear`} />
      </div>
      {second && (
        <div className="eval-table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th className="eval-left">If the second-best model were used</th>
                <th>PDS</th><th>MAE</th><th>Δ PDS</th><th>Δ MAE</th>
              </tr>
            </thead>
            <tbody>
              {[best, second].map((e, i) => (
                <tr key={e.model}>
                  <td className="eval-left">{modelLabel(e.model)}{i === 0 ? ' (chosen)' : ' (second best)'}</td>
                  <td>{fmt(e.scores.full.pds_cosine, 4)}</td>
                  <td>{fmt(e.scores.full.mae, 4)}</td>
                  <td>{i === 0 ? '—' : fmtSigned(e.scores.full.pds_cosine - f.pds_cosine, 4)}</td>
                  <td>{i === 0 ? '—' : pct(f.mae > 0 ? (e.scores.full.mae - f.mae) / f.mae : null)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="xs faint">Predictions are advisory, not a replacement for validating a hit. Ranked by PDS on the same {best.n} held-out targets.</p>
    </>
  )
}

function Stage2Cost({ rate }: { rate: number | null }) {
  const { line } = useApp()
  const { state, mode, details } = useSim()
  const [split, setSplit] = useState<SplitLine | null>(null)
  useEffect(() => {
    let alive = true
    api.benchmarks()
      .then(r => { if (alive) setSplit(parseArchive(r.sources).splits.find(s => s.dataset === line) ?? null) })
      .catch(() => { if (alive) setSplit(null) })
    return () => { alive = false }
  }, [line])

  const cmp = state?.comparison
  const pds = cmp?.metrics.pds
  const selected = pds?.curves.selected
  const randomFinal = pds?.random_mean_curve[pds.random_mean_curve.length - 1]
  const policy = typeof state?.config?.policy === 'string' ? state.config.policy : undefined
  const saved = cmp?.complete && selected && randomFinal !== undefined ? labelsSaved(selected, randomFinal, state?.fixed?.batch ?? 20) : null
  const gap = pds ? (pds.pds_gain_auc_absolute ?? null) : null
  const noisy = withinNoise(gap, pds?.random_auc_sd ?? null)
  const swap = split && split.selected !== null && split.hybrid !== null ? split.hybrid - split.selected : null
  const chosen = swap === null || swap <= 0 // label the archive's winner "chosen" only when it really is
  const roundRows =Object.values(details).sort((a, b) => a.round - b.round)

  return (
    <>
      {mode === 'idle' || !cmp ? (
        <Empty title="No simulation run loaded">Start or replay a run in the Active Learning Lab to see labels saved.</Empty>
      ) : saved === null ? (
        <Notice>Finish the run to round {state?.fixed?.rounds ?? 10} to see labels saved.</Notice>
      ) : (
        <>
          <div className="eval-tiles">
            <Stat label="Labels saved vs Random" value={Math.round(saved)}
              sub={`${policy ? policyLabel(policy) : 'Selected policy'} reaches Random's final PDS this many labels sooner`} />
            <Stat label="Lab cost saved" value={fmtMoney(dollars(Math.round(saved), rate))}
              sub={rate === null ? 'Enter a cost per experiment above' : `${Math.round(saved)} × ${fmtMoney(rate)}`} />
            <Stat label="PDS ALC-AUC gain" value={fmtSigned(gap, 4)} sub="Selected − Random mean" />
          </div>
          {noisy && <Notice tone="warn">This gap is smaller than Random seed variation, so it is not evidence the policy saves labels.</Notice>}
        </>
      )}
      {split ? (
        <div className="eval-table-wrap">
          <table className="data">
            <thead>
              <tr><th className="eval-left">Archived, {split.n} splits, {line}</th><th>PDS ALC-AUC</th><th>vs Random</th></tr>
            </thead>
            <tbody>
              {([[`Calibrated Hybrid${chosen ? ' (chosen)' : ''}`, split.selected], [`Hybrid${chosen ? ' (second best)' : ''}`, split.hybrid],
                ['Random (5 seeds)', split.random], ['Ridge-Linear', split.ridge]] as const).map(([label, v]) => (
                <tr key={label}>
                  <td className="eval-left">{label}</td>
                  <td>{fmt(v, 4)}</td>
                  <td>{v !== null && split.random !== null ? fmtSigned(v - split.random, 4) : 'n/a'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="xs muted">
            Beat Random in {split.wins} of {split.n} splits, gain {fmtSigned(split.gain, 4)} ± {fmt(split.gainSd, 4)}.
            Picking the other policy moves ALC-AUC by {fmtSigned(swap, 4)}
            {swap !== null && split.gainSd !== null && Math.abs(swap) < split.gainSd ? ', well inside that spread.' : '.'}
          </p>
        </div>
      ) : null}
      {roundRows.length > 0 && (
        <div className="eval-table-wrap">
          <table className="data">
            <thead><tr><th className="eval-left">Gene set chosen in round</th><th>PDS after</th><th>Random set</th><th>Difference</th></tr></thead>
            <tbody>
              {roundRows.map(d => (
                <tr key={d.round}>
                  <td className="eval-left">Round {d.round} · {d.newly_labelled} genes</td>
                  <td>{fmt(d.scores.after.pds, 4)}</td>
                  <td>{fmt(d.scores.random_after.pds, 4)}</td>
                  <td>{fmtSigned(d.scores.selected_minus_random.pds, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="xs faint">Only rounds opened in the Lab are listed.</p>
        </div>
      )}
    </>
  )
}

export function CostSection() {
  const { rate: raw, setRate: setRaw, validate, setValidate, rateValue: rate, validatePct } = useCostAssumptions()
  const input = (
    <div className="eval-controls">
      <label>
        <span className="xs muted">Validate in lab, % (assumption)</span>
        <input className="field" type="number" min={0} max={100} inputMode="decimal"
          value={validate} onChange={e => setValidate(e.target.value)} aria-label="Percent of predictions validated in the lab" />
      </label>
      <label>
        <span className="xs muted">Cost per experiment (assumption)</span>
        <input className="field" type="number" min={0} inputMode="decimal"
          value={raw} onChange={e => setRaw(e.target.value)} aria-label="Cost per experiment in dollars" />
      </label>
    </div>
  )
  return (
    <section className="card eval-section" data-tour="eval-cost">
      <SectionHead chip="Impact" title="What our decisions save" aside={input} />
      <p className="eval-sub">Counts come from the data. The validation share and the rate are assumptions, shared with the Overview. $30 is a published lower-bound estimate per perturbation (<a href="https://www.biorxiv.org/content/10.1101/2023.12.12.571389v1.full" target="_blank" rel="noreferrer">Huang et al. 2023</a>); use your lab's quote.</p>
      <h3 className="label-micro">Stage 1 · predicting instead of running the experiment</h3>
      <Stage1Cost rate={rate} validatePct={validatePct} />
      <h3 className="label-micro">Stage 2 · choosing which genes to label</h3>
      <Stage2Cost rate={rate} />
    </section>
  )
}
