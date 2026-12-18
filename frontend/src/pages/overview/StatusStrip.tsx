import { CountUp } from '../../components/CountUp'
import { ModeBadge, Stat } from '../../components/ui'
import { modelLabel, policyLabel } from '../../lib/format'
import { useApp } from '../../state/app'
import { useSim } from '../../state/sim'

/** Six tiles, one idea each, same shape: label, one-line value, one-line sub. */
export function StatusStrip() {
  const { config, line, stage1 } = useApp()
  const { state, shown, total } = useSim()
  const cfg = state?.config ?? config?.defaults
  const fixed = state?.fixed ?? config?.fixed
  const s1 = stage1.loaded && stage1.line === line ? stage1.metadata : undefined
  const budget = fixed ? fixed.initial + fixed.batch * shown : null
  const finalBudget = fixed ? fixed.initial + fixed.batch * fixed.rounds : null
  const completion = total > 0 ? (shown / total) * 100 : 0

  return (
    <section className="overview-status" data-tour="status-strip" aria-label="Status">
      <div className="overview-strip">
        <Stat label="Cell line" value={<span className="overview-text">{line}</span>} sub="Switch in the top bar" />
        <Stat
          label="Stage 1 · predictor"
          value={<span className="overview-text">{s1 ? `Phase ${s1.version}` : 'Not loaded'}</span>}
          sub={config ? (config.checkpoints[line] ? 'Frozen checkpoint ready' : 'Checkpoint missing') : 'n/a'}
        />
        <Stat
          label="Stage 2 · learner"
          value={<span className="overview-text">{cfg ? policyLabel(cfg.policy) : '—'}</span>}
          sub={cfg ? `${modelLabel(cfg.model).replace(' (live refit)', '')} · ${cfg.split_mode} split` : '—'}
        />
        <Stat label="Run mode" value={<ModeBadge size="sm" />} sub={state?.replay_source ?? (state?.status.complete ? 'All rounds done' : 'No run yet')} />
        <Stat
          label="Round"
          value={<span className="overview-text" aria-live="polite"><CountUp value={shown} />/{total}</span>}
          sub={
            <span className="overview-bar" role="progressbar" aria-label="Completion" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(completion)}>
              <span style={{ width: `${completion}%` }} />
            </span>
          }
        />
        <Stat
          label="Labelled targets"
          value={<span className="overview-text" aria-live="polite"><CountUp value={budget} /></span>}
          sub={finalBudget ? `of ${finalBudget} · ${fixed ? fixed.batch * shown : 0} acquired` : 'n/a'}
        />
      </div>
    </section>
  )
}
