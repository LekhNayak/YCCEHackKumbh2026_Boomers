import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useSim } from '../../state/sim'
import { Empty, ModeBadge, Notice, Segmented } from '../../components/ui'
import { METRICS } from '../../lib/format'
import type { Metric } from '../../api/types'
import { SectionHead } from './SectionHead'
import { Stage2Chart } from './Stage2Chart'
import { GapTiles } from './GapTiles'
import { ArmTable } from './ArmTable'

export function Stage2Section() {
  const { state, mode } = useSim()
  const [metric, setMetric] = useState<Metric>('pds')
  const cmp = state?.comparison
  const summary = cmp?.metrics[metric]
  const pds = cmp?.metrics.pds
  const randomSeeds = summary ? Object.keys(summary.curves).filter(a => a.startsWith('random:')).length : 0
  const scored = summary ? Object.keys(summary.alc_auc).length > 0 : false
  const policy = typeof state?.config?.policy === 'string' ? state.config.policy : undefined

  return (
    <section className="card eval-section" data-tour="eval-stage2">
      <SectionHead chip="Stage 2 · Simulated Oracle" title="Active learning against Random" aside={<ModeBadge />} />
      {mode === 'idle' || !cmp || !state ? (
        <Empty title="No simulation run to compare yet">
          Start or replay a run in the <Link to="/app/lab">Active Learning Lab</Link>.
        </Empty>
      ) : (
        <>
          <div className="eval-row-between">
            <Segmented value={metric} onChange={setMetric} options={METRICS.map(m => ({ value: m.key, label: m.short }))} />
          </div>
          {!cmp.complete && (
            <Notice>Partial run after round {cmp.n_rounds}. ALC-AUC uses the rounds so far and is not comparable to a complete run.</Notice>
          )}
          {!summary || !scored ? (
            <Notice>{summary ? 'No round has been scored yet.' : 'This metric is not defined for the current run (a null value in the comparison).'}</Notice>
          ) : (
            <>
              <Stage2Chart metric={metric} summary={summary} nRounds={cmp.n_rounds} policy={policy} />
              <GapTiles metric={metric} summary={summary} pds={pds} complete={cmp.complete} randomSeeds={randomSeeds} />
              <p className="xs muted">Normalised area under the curve over rounds 1–10; round 0 is excluded.</p>
              <ArmTable summary={summary} policy={policy} complete={cmp.complete} nRounds={cmp.n_rounds} />
            </>
          )}
        </>
      )}
    </section>
  )
}
