import type { ReactNode } from 'react'
import { CalibrationBins, Scatter, Sparkline } from '../../components/charts'
import type { UncertaintyBlock } from '../../api/types'
import { Notice, Stat } from '../../components/ui'
import { fmt } from '../../lib/format'
import type { ArmBlocks } from './useArmBlocks'

export type UncKind = 'calibrated' | 'raw'

/** Spearman, scatter and calibration bins for one block (calibrated or raw spread). */
export function BlockReadout({ kind, block, trend }: { kind: UncKind; block: UncertaintyBlock; trend?: ReactNode }) {
  const cal = kind === 'calibrated'
  const points = block.scatter.map(p => ({ x: p.uncertainty, y: p.actual_mae }))
  const xLabel = cal ? 'Calibrated estimated MAE' : 'Raw spread (arbitrary scale)'
  return (
    <div className="stack">
      <div className="unc-pair">
        <Stat label="Spearman ρ" value={fmt(block.spearman, 3)} sub="rank match with actual held-out MAE" />
        {trend}
      </div>
      <div className="stack">
        <div className="label-micro">{points.length} held-out targets</div>
        <Scatter
          points={points}
          xLabel={xLabel}
          yLabel="Actual held-out MAE"
          trend
          height={240}
          caption={`${points.length} held-out perturbations: ${xLabel} against actual held-out MAE`}
        />
      </div>
      {!cal && <Notice>Raw spread is a ranking signal: its scale is arbitrary, so only observed MAE is drawn.</Notice>}
      <CalibrationBins
        bins={block.calibration_bins}
        uncertaintyLabel={cal ? 'Calibrated estimated MAE' : 'Raw spread'}
        showUncertaintyBars={cal}
        height={220}
        caption={`Deciles of ${xLabel.toLowerCase()} with mean observed MAE per bin`}
      />
    </div>
  )
}

/** Spearman per round for the chosen block, from the cached rounds 0..shown. */
export function Trend({ blocks, kind, shown }: { blocks: ArmBlocks; kind: UncKind; shown: number }) {
  const idx = Array.from({ length: shown + 1 }, (_, r) => r)
  const values = idx.map(r => blocks.rounds[r]?.uncertainty[kind]?.spearman ?? null)
  const have = idx.filter(r => blocks.rounds[r]).length
  return (
    <div className="tile stack">
      <div className="label-micro">Spearman across rounds</div>
      <Sparkline values={values} height={56} color="var(--ink)" caption={`Spearman rank correlation per round, ${kind} block`} />
      <div className="xs muted">
        Read the direction, not a trend · {have}/{shown + 1} rounds loaded
      </div>
      {blocks.loading && !blocks.busy && <div className="xs muted">Loading rounds…</div>}
      {blocks.busy && <div className="xs muted">Paused while the backend is busy.</div>}
      {blocks.error && <Notice tone="bad">{blocks.error}</Notice>}
    </div>
  )
}
