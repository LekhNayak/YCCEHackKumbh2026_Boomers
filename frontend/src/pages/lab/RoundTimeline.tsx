import { Activity, Check, Loader2, Lock, RefreshCw, type LucideIcon } from 'lucide-react'
import { Card } from '../../components/ui'
import { useSim, type TraceStage } from '../../state/sim'
import type { RoundSummary } from '../../api/types'
import './RoundTimeline.css'

type CellState = 'pending' | 'processing' | 'select' | 'oracle' | 'update' | 'evaluating' | 'complete'
const LABEL: Record<CellState, string> = {
  pending: 'Pending', processing: 'Processing', select: 'Acquisition complete', oracle: 'Oracle revealed',
  update: 'Model updated', evaluating: 'Evaluating', complete: 'Evaluation complete',
}
const FROM_STAGE: Record<TraceStage, CellState | null> = {
  idle: null, computing: 'processing', select: 'select', oracle: 'oracle', update: 'update', evaluate: 'evaluating',
}
const ICON: Partial<Record<CellState, LucideIcon>> = { processing: Loader2, oracle: Lock, update: RefreshCw, evaluating: Activity, complete: Check }
const ROUNDS = Array.from({ length: 11 }, (_, n) => n)   // Initial, then rounds 1..10
const name = (n: number) => (n === 0 ? 'Initial' : String(n))

export function RoundTimeline() {
  const { state, shown, mode, stage, traceRound, selectedRound, selectRound, loadDetail } = useSim()
  const run = mode !== 'idle'
  const fixed = state?.fixed
  const rounds: RoundSummary[] = state?.rounds ?? []
  const byRound = (n: number) => rounds.find(r => r.round === n)

  const cellState = (n: number): CellState => {
    if (n === 0) return run ? 'complete' : 'pending'
    const flight = FROM_STAGE[stage]
    if (n === traceRound && flight) return flight
    return run && n <= shown ? 'complete' : 'pending'
  }
  const newly = (n: number): number | null => (n === 0 ? null : (byRound(n)?.new ?? fixed?.batch ?? null))
  const total = (n: number): number | null => {
    if (n === 0) return fixed?.initial ?? null
    const r = byRound(n)
    if (r) return r.labelled
    return fixed ? fixed.initial + fixed.batch * n : null
  }
  const count = (v: number | null) => (v === null ? (run ? 'n/a' : '—') : String(v))

  const selKey = selectedRound ?? 0
  const pick = (n: number) => { selectRound(n === 0 ? null : n); if (n > 0) void loadDetail(n) }
  const status = !run ? 'No run yet. Initialize a run to start the first round.'
    : traceRound > 0 ? `Round ${traceRound} · ${LABEL[cellState(traceRound)]}`
    : shown > 0 ? `Round ${shown} · ${LABEL.complete}`
    : 'Initial training set ready. No round has run yet.'

  return (
    <Card tour="round-timeline" title="Ten rounds" className="round-timeline-card">
      <div className="round-timeline-scroll">
        <ol className="round-timeline-track">
          {ROUNDS.map(n => {
            const st = cellState(n)
            const selected = run && selKey === n
            const Icon = ICON[st]
            const dot = `round-timeline-dot is-${st}${selected ? ' is-selected' : ''}`
            const inner = (
              <>
                {Icon && <Icon size={12} className={st === 'processing' ? 'spin' : st === 'evaluating' ? 'pulse' : undefined} aria-hidden="true" />}
                {st === 'select' && <span className="round-timeline-pip" aria-hidden="true" />}
              </>
            )
            return (
              <li key={n} className={`round-timeline-cell is-${st}`}>
                {st === 'complete' ? (
                  <button type="button" className={dot} aria-pressed={selected}
                    aria-label={`Round ${name(n)}: ${LABEL[st]}. Show this round`} onClick={() => pick(n)}>{inner}</button>
                ) : (
                  <span className={dot}>{inner}</span>
                )}
                <span className="round-timeline-num">{name(n)}</span>
                <span className="round-timeline-delta">{n === 0 ? '—' : newly(n) === null ? count(null) : `+${newly(n)}`}</span>
                <span className="round-timeline-total">{count(total(n))}</span>
              </li>
            )
          })}
        </ol>
      </div>
      <p className="round-timeline-status" aria-live="polite">{status}</p>
      <details className="round-timeline-table">
        <summary className="xs muted" style={{ cursor: 'pointer' }}>Budget table</summary>
        <table className="data">
          <thead>
            <tr><th scope="col">Round</th><th scope="col">Newly acquired</th><th scope="col">Total labelled</th></tr>
          </thead>
          <tbody>
            {ROUNDS.map(n => {
              const future = !run || n > shown
              const selected = run && selKey === n
              return (
                <tr key={n} className={`${future ? 'is-future' : ''} ${selected ? 'is-selected' : ''}`}>
                  <td>{name(n)}</td>
                  <td>{n === 0 ? '—' : count(newly(n))}</td>
                  <td>{count(total(n))}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </details>
    </Card>
  )
}
