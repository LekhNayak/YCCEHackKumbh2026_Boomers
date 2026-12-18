import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Loader2 } from 'lucide-react'
import { api } from '../../api/client'
import type { PredictionRun, SignalStat } from '../../api/types'
import { Card, Notice } from '../../components/ui'
import { fmt, modelLabel } from '../../lib/format'
import { explain } from './explorerData'

type Estimate = { state: 'loading' } | { state: 'ready'; stat: SignalStat | null } | { state: 'error'; message: string }

function EstimateText({ estimate }: { estimate: Estimate }) {
  if (estimate.state === 'loading') {
    return <p className="xs muted" aria-live="polite"><Loader2 size={13} className="spin" aria-hidden /> Estimating error…</p>
  }
  if (estimate.state === 'error') return <Notice tone="bad">{estimate.message}</Notice>
  if (!estimate.stat) return <p className="xs muted">Estimated error is not available for this model</p>
  const { value, percentile } = estimate.stat
  return (
    <p className="predict-estimate-value">
      <span className="big-num">{fmt(value, 3)}</span>
      <span className="xs muted">
        {percentile !== null ? `higher than ${Math.round(percentile)}% of development targets` : 'percentile n/a'} (advisory)
      </span>
    </p>
  )
}

export function TargetDetail({ run }: { run: PredictionRun }) {
  const [estimate, setEstimate] = useState<Estimate>({ state: 'loading' })

  useEffect(() => {
    if (!run.estimated_error_available) return
    let alive = true
    api.uncertainty(run.target.index)
      .then(r => { if (alive) setEstimate({ state: 'ready', stat: r.estimated_absolute_error }) })
      .catch(e => { if (alive) setEstimate({ state: 'error', message: explain(e) }) })
    return () => { alive = false }
  }, [run])

  return (
    <Card title="Target detail" tour="target-detail">
      <div className="predict-target-head">
        <span className="predict-target-symbol">{run.target.symbol}</span>
        <code className="predict-target-key">{run.target.key}</code>
      </div>
      <div className="hstack">
        <span className="chip">{run.cell_line}</span>
        <span className="chip">{modelLabel(run.model)} {run.version}</span>
        <span className="chip outline">{run.status}</span>
      </div>
      <div className="stack">
        <span className="label-micro">Estimated absolute error</span>
        {run.estimated_error_available
          ? <EstimateText estimate={estimate} />
          : <p className="xs muted">Estimated error is not available for this model</p>}
      </div>
      <p className="xs muted">Why a held-out target? It was held out of training, so the model never fitted to it.</p>
      <div>
        <Link to="/app/uncertainty" className="btn btn-outline sm">Open Uncertainty analysis</Link>
      </div>
    </Card>
  )
}
