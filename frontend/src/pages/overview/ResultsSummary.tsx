import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Loader2 } from 'lucide-react'
import { ProgressLoader } from '../../components/ProgressLoader'
import { Card, Empty, ModeBadge, Notice, Stat } from '../../components/ui'
import { useApp } from '../../state/app'
import { useSim } from '../../state/sim'
import { errMsg, fmt, fmtSigned, modelLabel, policyLabel } from '../../lib/format'
import { bestModel } from '../predict/explorerData'

export function ResultsSummary() {
  return (
    <div className="overview-results" data-tour="results-summary">
      <Stage1Scores />
      <Stage2Outcome />
    </div>
  )
}

function Stage1Scores() {
  const { config, line, evaluations, evaluating, evaluate, loadModel, stage1 } = useApp()
  const [err, setErr] = useState<string | null>(null)
  // The best model for this line that the server can actually serve, not a fixed name:
  // a missing checkpoint moves this panel down the ranking instead of breaking it.
  const best = bestModel(config, line)
  const ev = evaluations[`${line}:${best}`]
  const busy = evaluating || stage1.loading

  const run = async () => {
    setErr(null)
    try {
      // Scoring a model that failed to load used to reach the backend with no model and
      // surface its TypeError. stage1.error already says why the load failed.
      if (!(stage1.loaded && stage1.line === line && stage1.name === best)
          && !await loadModel(best, line)) return
      await evaluate()
    } catch (e) { setErr(errMsg(e)) }
  }

  return (
    <Card title="Prediction accuracy" aside={<span className="chip outline">Stage 1 · {modelLabel(best)}</span>}>
      {ev ? (
        <>
          <div className="overview-tiles">
            <Stat label="PDS (cosine) ↑" value={fmt(ev.scores.full.pds_cosine)} sub={`${ev.n} targets · ${ev.partition}`} />
            <Stat label="MAE ↓" value={fmt(ev.scores.full.mae)} sub="lower is better" />
          </div>
          <p className="xs muted">
            Baselines, PDS (cosine): Perturbation-Mean {fmt(ev.scores.mean.pds_cosine)} · Ridge-Linear {fmt(ev.scores.ridge.pds_cosine)}
          </p>
        </>
      ) : (
        <div className="overview-compute">
          <p className="xs muted">Computed once per cell line, then cached.</p>
          <button type="button" className="btn btn-primary" onClick={run} disabled={busy}>
            {busy && <Loader2 size={15} className="spin" />}
            {busy ? 'Computing…' : 'Compute Stage 1 scores (~30 s)'}
          </button>
          <ProgressLoader active={busy} expectedSec={stage1.loading ? 42 : 32} compact
            steps={[{ at: 0, label: `Loading ${modelLabel(best)}` }, { at: 15, label: 'Scoring held-out development targets' }, { at: 70, label: 'Scoring the baselines' }]} />
        </div>
      )}
      {(err ?? stage1.error) && <Notice tone="bad">{err ?? stage1.error}</Notice>}
    </Card>
  )
}

function Stage2Outcome() {
  const { state, mode } = useSim()
  const cmp = state?.comparison
  const pds = cmp?.metrics.pds
  const aside = (
    <>
      <span className="chip outline">Stage 2 · live simulation</span>
      <ModeBadge size="sm" />
    </>
  )

  if (mode === 'idle' || !cmp || !pds) {
    return (
      <Card title="Active learning outcome" aside={aside}>
        <Empty title="No simulation run yet">
          Start one in the <Link to="/app/lab">Active Learning Lab</Link>.
        </Empty>
      </Card>
    )
  }

  const r = cmp.n_rounds
  const when = cmp.complete ? `after round ${r}` : `after round ${r} (partial)`
  const policy = state?.config ? policyLabel(state.config.policy) : 'Selected policy'
  const finalPds = pds.curves.selected?.at(-1) ?? null
  const finalMae = cmp.metrics.mae?.curves.selected?.at(-1) ?? null
  const alc = pds.alc_auc.selected ?? null
  const gap = cmp.pds_gain_auc_absolute ?? null
  const sd = cmp.random_auc_sd ?? null
  const arms = state?.random_arms?.length ?? 0
  const within = gap !== null && (sd === null || Math.abs(gap) < sd)

  return (
    <Card title="Active learning outcome" aside={aside}>
      <div className="overview-tiles">
        <Stat label="PDS (cosine) ↑" value={fmt(finalPds)} sub={`${policy} · ${when}`} />
        <Stat label="MAE ↓" value={fmt(finalMae)} sub={`lower is better · ${when}`} />
        <Stat
          label={<span title="Normalised trapezoid over rounds 1–10; round 0 excluded">ALC-AUC (PDS) ↑</span>}
          value={fmt(alc)}
          sub={policy}
        />
        <Stat
          label="Selected − Random ↑"
          value={fmtSigned(gap, 4)}
          sub={sd === null ? 'SD: n/a (one Random seed)' : `Random SD ${fmt(sd, 4)} · ${arms} Random arm${arms === 1 ? '' : 's'}`}
        />
      </div>
      {within && <p className="xs muted">within Random seed variation / SD unavailable</p>}
    </Card>
  )
}
