import { useCallback, useEffect, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { api } from '../api/client'
import type { DevTarget, PredictionRun } from '../api/types'
import { Empty, Loading, Notice, PageHead, Segmented } from '../components/ui'
import { useApp } from '../state/app'
import { ModelMeta } from './predict/ModelMeta'
import { ModelPicker } from './predict/ModelPicker'
import { ResultsGrid } from './predict/ResultsGrid'
import { TargetPicker } from './predict/TargetPicker'
import { DEFAULT_MODEL, TOP_OPTIONS, bestModel, explain, needsCheckpoint } from './predict/explorerData'
import './PredictionExplorer.css'

export function PredictionExplorer() {
  const { line, config, stage1, loadModel } = useApp()
  const [pick, setPick] = useState(DEFAULT_MODEL)
  const [targets, setTargets] = useState<DevTarget[] | null>(null)
  const [targetsError, setTargetsError] = useState<string | null>(null)
  const [selected, setSelected] = useState<DevTarget | null>(null)
  const [result, setResult] = useState<{ run: PredictionRun; n: number } | null>(null)
  const [running, setRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [topN, setTopN] = useState(8)
  const [hideSelf, setHideSelf] = useState(false)
  const autoLine = useRef<string | null>(null)
  const runSeq = useRef(0)

  const loadedHere = stage1.loaded && stage1.line === line
  const modelValue = loadedHere && stage1.name ? stage1.name : pick
  const readyLine = stage1.loaded ? stage1.line : undefined
  const checkpointKey = stage1.loaded ? `${stage1.line}:${stage1.name}` : ''
  const run = result?.run ?? null
  const canRun = loadedHere && !stage1.loading && selected !== null && !running
  const best = bestModel(config, line)
  // Only the checkpoint-backed kinds need that file. The archive-only models (including the
  // ranked default here) do not, so the warning no longer fires for them.
  const missingCheckpoint = config?.checkpoints[line] === false && needsCheckpoint(config, line, modelValue)
    ? `checkpoints/phase30/${line}/model.pt` : null
  const options = config?.prediction_models[line]?.map(m => m.name) ?? []

  // Auto-load the best servable model once per global line change. The guard stops a failed
  // load from retrying in a loop.
  useEffect(() => {
    // Wait for /api/config: the ranking lives there, and auto-loading before it lands would
    // pin the fallback name for the rest of the session.
    if (!config || autoLine.current === line) return
    autoLine.current = line
    if (!loadedHere) {
      setPick(best)
      void loadModel(best, line)
    }
  }, [best, config, line, loadedHere, loadModel])

  // Targets belong to the loaded panel: refetch when the loaded line changes.
  useEffect(() => {
    if (!readyLine) return
    let alive = true
    setTargets(null)
    setTargetsError(null)
    api.targets()
      .then(r => { if (alive) { setTargets(r.targets); setSelected(r.targets[0] ?? null) } })
      .catch(e => { if (alive) setTargetsError(explain(e)) })
    return () => { alive = false }
  }, [readyLine])

  // A result from another checkpoint is not comparable: drop it and any in-flight request.
  useEffect(() => {
    runSeq.current += 1
    setResult(null)
    setRunError(null)
    setRunning(false)
  }, [checkpointKey])

  const predict = useCallback(async (t: DevTarget) => {
    const seq = ++runSeq.current
    setRunning(true)
    setRunError(null)
    try {
      const r = await api.predict(t.index, 100)
      if (seq === runSeq.current) setResult(p => ({ run: r, n: (p?.n ?? 0) + 1 }))
    } catch (e) {
      if (seq === runSeq.current) setRunError(explain(e))
    } finally {
      if (seq === runSeq.current) setRunning(false)
    }
  }, [])

  // Exploring is fluid: once a result is shown, selecting another target re-runs after a short pause.
  useEffect(() => {
    if (!selected || !run || run.target.index === selected.index) return
    const timer = window.setTimeout(() => { void predict(selected) }, 250)
    return () => window.clearTimeout(timer)
  }, [selected, run, predict])

  const chooseModel = (name: string) => {
    setPick(name)
    void loadModel(name, line)
  }

  return (
    <div className="predict-page">
      <div className="predict-head">
        <PageHead title="Prediction Explorer" sub="Predicted expression shift for a held-out development target. Frozen Stage 1 model." />
      </div>
      <div className="predict-body">
        <aside className="predict-rail" data-tour="predict-controls" aria-label="Prediction controls">
          <ModelPicker
            value={modelValue}
            options={options.length ? options : [modelValue]}
            loading={stage1.loading}
            error={stage1.error}
            missingCheckpoint={missingCheckpoint}
            onChange={chooseModel}
          />
          {loadedHere && stage1.metadata && stage1.name && <ModelMeta name={stage1.name} meta={stage1.metadata} />}
          <TargetPicker
            targets={targets}
            error={targetsError}
            selected={selected}
            ready={stage1.loaded}
            onSelect={setSelected}
          />
          <div className="predict-section">
            <span className="label-micro">Genes per sign</span>
            <Segmented value={topN} onChange={setTopN} options={TOP_OPTIONS} />
            <button type="button" className="btn btn-primary" aria-busy={running} disabled={!canRun}
              onClick={() => { if (selected) void predict(selected) }}>
              {running && <Loader2 size={14} className="spin" aria-hidden />}
              {running ? 'Running…' : 'Run inference'}
            </button>
            {runError && <Notice tone="bad">{runError}</Notice>}
          </div>
        </aside>

        <section className="predict-results" aria-label="Prediction results">
          {result ? (
            <ResultsGrid key={result.n} run={result.run} topN={topN} hideSelf={hideSelf} onHideSelf={setHideSelf} />
          ) : running ? (
            <Loading label="Running inference…" />
          ) : (
            <Empty title={stage1.loaded ? 'No prediction yet' : 'No checkpoint loaded'}>
              {stage1.loaded
                ? 'Choose a held-out target on the left and run inference. Selecting another target re-runs it.'
                : 'The frozen Stage 1 checkpoint loads automatically for the active cell line.'}
            </Empty>
          )}
        </section>
      </div>
    </div>
  )
}
