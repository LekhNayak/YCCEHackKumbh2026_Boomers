import { useState } from 'react'
import { Loader2, Play } from 'lucide-react'
import { useApp } from '../../state/app'
import { bestModel } from '../predict/explorerData'
import { Empty, Notice, Select } from '../../components/ui'
import { ProgressLoader } from '../../components/ProgressLoader'
import { errMsg, modelLabel } from '../../lib/format'
import { MetricTable, type TableRow } from './MetricTable'
import { ScoreBars, type BarItem } from './ScoreBars'
import { SectionHead } from './SectionHead'

// The two baselines come from every cached evaluation; they are shown once, never as model rows.
const BASELINES = ['mean', 'ridge']
const STEPS = [
  { at: 0, label: 'Loading the frozen checkpoint' },
  { at: 12, label: 'Scoring the model on held-out development targets' },
  { at: 62, label: 'Scoring the Perturbation-Mean and Ridge-Linear baselines' },
  { at: 88, label: 'Finalising the table' },
]

export function Stage1Section() {
  const { config, line, stage1, loadModel, evaluations, evaluate, evaluating } = useApp()
  const models = config?.prediction_models[line] ?? []
  const [picked, setPicked] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const current = picked ?? models.find(m => m.name === bestModel(config, line))?.name ?? models[0]?.name ?? ''
  const busy = evaluating || stage1.loading

  const evs = Object.values(evaluations).filter(e => e.cell_line === line)
  const order = models.map(m => m.name)
  const modelRows: TableRow[] = evs
    .filter(e => !BASELINES.includes(e.model))
    .sort((a, b) => order.indexOf(a.model) - order.indexOf(b.model))
    .map(e => ({ key: e.model, label: modelLabel(e.model), score: e.scores.full }))
  const base = evs[0]
  const rows: TableRow[] = base
    ? [...modelRows,
      { key: 'mean', label: modelLabel('mean'), score: base.scores.mean },
      { key: 'ridge', label: modelLabel('ridge'), score: base.scores.ridge }]
    : modelRows
  const n = base?.n ?? null

  const run = async () => {
    setError(null)
    try {
      if ((stage1.line !== line || stage1.name !== current) && !await loadModel(current, line)) return
      await evaluate()
    } catch (e) { setError(errMsg(e)) }
  }

  const controls = (
    <div className="eval-controls">
      <Select label="Model" value={current} disabled={busy} onChange={e => setPicked(e.target.value)}>
        {models.map(m => <option key={m.name} value={m.name}>{modelLabel(m.name)}</option>)}
      </Select>
      <button type="button" className="btn btn-primary" onClick={run} disabled={busy || !current}>
        {busy ? <Loader2 size={14} className="spin" aria-hidden /> : <Play size={14} aria-hidden />}
        Run development evaluation (~30 s)
      </button>
    </div>
  )

  const shownError = error ?? (!stage1.loading && stage1.error ? stage1.error : null)
  const pdsItems: BarItem[] = rows.map(r => ({ key: r.key, label: r.label, value: r.score.pds_cosine }))
  const maeItems: BarItem[] = rows.map(r => ({ key: r.key, label: r.label, value: r.score.mae }))
  const maeMax = Math.max(0, ...rows.map(r => r.score.mae)) || 1

  return (
    <section className="card eval-section" data-tour="eval-stage1">
      <SectionHead chip="Stage 1 · Prediction" title="Development evaluation" aside={rows.length > 0 ? controls : undefined} />
      {shownError && <Notice tone="bad">{shownError}</Notice>}
      {rows.length === 0 ? (
        busy ? <ProgressLoader active expectedSec={stage1.loading ? 42 : 32} title="Running the development evaluation" steps={STEPS} /> : <Empty title={`No development evaluation for ${line} yet`}>{controls}</Empty>
      ) : (
        <>
          <ProgressLoader active={busy} expectedSec={32} compact steps={STEPS} />
          <div className="eval-bars">
            <ScoreBars title="PDS cosine" note="Higher is better · 0.5 = chance" items={pdsItems} max={1} reference={{ value: 0.5, label: 'chance' }} />
            <ScoreBars title="MAE" note="Lower is better" items={maeItems} max={maeMax} />
          </div>
          {n !== null && <p className="xs faint">Scored on {n} held-out development targets.</p>}
          <MetricTable rows={rows} />
          <p className="xs faint">PDS is the metric compatible with cell-eval2. The DES figures are overlap proxies, not the official DES.</p>
        </>
      )}
    </section>
  )
}
