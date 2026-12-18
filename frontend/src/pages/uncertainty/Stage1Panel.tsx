import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api, ApiError } from '../../api/client'
import type { DevTarget, Stage1Uncertainty } from '../../api/types'
import { Card, Empty, Loading, Notice, Select } from '../../components/ui'
import { ProgressLoader } from '../../components/ProgressLoader'
import { useApp } from '../../state/app'
import { bestModel, uncertaintyModels } from '../predict/explorerData'
import { errMsg, modelLabel } from '../../lib/format'
import { Stage1Readout } from './Stage1Readout'
import { TargetPicker } from './TargetPicker'

type Unc =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'busy' }
  | { status: 'error'; message: string }
  | { status: 'ready'; data: Stage1Uncertainty }

export function Stage1Panel() {
  const { line, stage1, loadModel, config } = useApp()
  const ready = stage1.loaded && stage1.line === line && !stage1.loading
  const loadedName = stage1.line === line ? stage1.name : undefined
  const autoTried = useRef<string | null>(null)

  // Auto-load the frozen model once per line; a failure is shown, not retried in a loop.
  useEffect(() => {
    const wanted = stage1.loaded && stage1.line === line
    if (config && !wanted && !stage1.loading && autoTried.current !== line) {
      autoTried.current = line
      void loadModel(bestModel(config, line), line)
    }
  }, [config, line, stage1.loaded, stage1.line, stage1.loading, loadModel])

  const [targets, setTargets] = useState<{ line: string; items: DevTarget[] } | null>(null)
  const [targetErr, setTargetErr] = useState<string | null>(null)
  const haveTargets = targets !== null && targets.line === line
  useEffect(() => {
    let alive = true
    if (ready && !haveTargets) {
      api.targets()
        .then(r => { if (alive) { setTargets({ line: r.line, items: r.targets }); setTargetErr(null) } })
        .catch((e: unknown) => { if (alive) setTargetErr(errMsg(e)) })
    }
    return () => { alive = false }
  }, [ready, haveTargets, line])

  const items = targets !== null && targets.line === line ? targets.items : []
  const [picked, setPicked] = useState<number | null>(null)
  const sel = items.find(t => t.index === picked) ?? items[0] ?? null
  const selIndex = sel?.index ?? null

  const [unc, setUnc] = useState<Unc>({ status: 'idle' })
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    if (ready && selIndex !== null) {
      setUnc({ status: 'loading' })
      timer = window.setTimeout(() => {
        api.uncertainty(selIndex)
          .then(data => { if (alive) setUnc({ status: 'ready', data }) })
          .catch((e: unknown) => {
            if (alive) setUnc(e instanceof ApiError && e.busy ? { status: 'busy' } : { status: 'error', message: errMsg(e) })
          })
      }, 250)
    } else {
      setUnc({ status: 'idle' })
    }
    return () => { alive = false; window.clearTimeout(timer) }
  }, [ready, selIndex, stage1.name, retry])

  // Every registered model that exposes a sigma, asked of its kind -- not a name list that
  // a new model has to be added to by hand.
  const base = uncertaintyModels(config, line)
  const names = base.length ? base : [bestModel(config, line)]
  const opts = loadedName && !names.includes(loadedName) ? [...names, loadedName] : names

  let body: ReactNode
  if (!ready && stage1.error) body = <Notice tone="bad">{stage1.error}</Notice>
  else if (!ready) body = <ProgressLoader active expectedSec={9} title={`Loading the model for ${line}`} steps={[{ at: 0, label: 'Reading the dataset' }, { at: 45, label: 'Loading the checkpoint' }, { at: 80, label: 'Listing held-out targets' }]} />
  else if (targetErr) body = <Notice tone="bad">{targetErr}</Notice>
  else if (!haveTargets) body = <Loading label="Loading targets…" />
  else if (items.length === 0) body = <Empty title="No development targets" />
  else if (unc.status === 'loading' || unc.status === 'idle') body = <Loading label="Estimating error for this target…" />
  else if (unc.status === 'busy') body = (
    <div className="stack">
      <Notice tone="warn">The backend is busy with another computation. Try again in a moment.</Notice>
      <button type="button" className="btn btn-outline sm" onClick={() => setRetry(n => n + 1)}>Retry</button>
    </div>
  )
  else if (unc.status === 'error') body = (
    <div className="stack">
      <Notice tone="bad">{unc.message}</Notice>
      <button type="button" className="btn btn-outline sm" onClick={() => setRetry(n => n + 1)}>Retry</button>
    </div>
  )
  else body = <Stage1Readout data={unc.data} />

  return (
    <Card
      title="One prediction, one target"
      tour="unc-stage1"
      aside={<span className="chip">Stage 1 · {modelLabel(loadedName ?? bestModel(config, line))}</span>}
    >
      <div className="unc-controls">
        <Select
          label="Model"
          value={loadedName ?? bestModel(config, line)}
          disabled={stage1.loading}
          onChange={e => void loadModel(e.target.value, line)}
        >
          {opts.map(m => <option key={m} value={m}>{modelLabel(m)}</option>)}
        </Select>
        <TargetPicker items={items} value={selIndex} onChange={setPicked} />
      </div>
      {body}
    </Card>
  )
}
