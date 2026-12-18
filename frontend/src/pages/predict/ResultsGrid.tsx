import type { PredictionRun } from '../../api/types'
import { EnsembleCard } from './EnsembleCard'
import { ShiftCard } from './ShiftCard'
import { TargetDetail } from './TargetDetail'
import { chartRows } from './explorerData'

interface Props {
  run: PredictionRun
  topN: number
  hideSelf: boolean
  onHideSelf: (v: boolean) => void
}

/** Remounted per result (keyed by the parent), so the fade and per-result fetches restart cleanly. */
export function ResultsGrid({ run, topN, hideSelf, onHideSelf }: Props) {
  const rows = chartRows(run, topN, hideSelf)
  return (
    <div className="predict-fade predict-grid">
      <ShiftCard run={run} rows={rows} k={topN} hideSelf={hideSelf} onHideSelf={onHideSelf} />
      <EnsembleCard run={run} rows={rows} />
      <TargetDetail run={run} />
    </div>
  )
}
