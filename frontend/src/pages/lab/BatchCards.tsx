import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { Card, Empty, Loading, Notice } from '../../components/ui'
import { useSim } from '../../state/sim'
import type { BatchTarget } from '../../api/types'
import { errMsg, fmt, isExploration, prefersReducedMotion } from '../../lib/format'
import './BatchCards.css'

const isNum = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v)
const recorded = (v: number | null | undefined) => (isNum(v) ? fmt(v, 3) : 'not recorded')

type SignalKey = 'estimated_mae' | 'mlp_sd' | 'family_gap' | 'marginal_gain' | 'priority_weight'
const SIGNALS: { key: SignalKey; name: string; meaning: string }[] = [
  { key: 'estimated_mae', name: 'Estimated absolute error', meaning: 'Calibrated estimate of the mean absolute error.' },
  { key: 'mlp_sd', name: 'Model spread', meaning: 'How uncertain the model is about this row on its own terms: spread of the residual MLP members for Phase 3.0, GP posterior variance for the paired-screen model.' },
  { key: 'family_gap', name: 'Model family gap', meaning: 'Disagreement between the model\u2019s two halves: |MLP \u2212 kernel| for Phase 3.0, |transfer anchor \u2212 context kernel| for the paired-screen model.' },
  { key: 'marginal_gain', name: 'Marginal gain', meaning: 'Variance reduction gain recorded for this pick.' },
  { key: 'priority_weight', name: 'Priority weight', meaning: 'Weight used by the greedy rule.' },
]

function signalValue(t: BatchTarget, key: SignalKey) {
  const v = t[key]
  if (isNum(v)) return fmt(v, 3)
  if (key === 'priority_weight' && isExploration(t.reason)) return 'none (exploration pick)'
  return 'not recorded'
}

function BatchTile({ t, index, maxErr, animate, step, active, onPick }: {
  t: BatchTarget; index: number; maxErr: number; animate: boolean; step: number; active: boolean; onPick: (p: number) => void
}) {
  const exploration = isExploration(t.reason)
  const metric = isNum(t.estimated_mae) ? `est. error ${fmt(t.estimated_mae, 3)}`
    : isNum(t.family_gap) ? `family gap ${fmt(t.family_gap, 3)}` : null
  const bar = isNum(t.estimated_mae) && maxErr > 0 ? Math.min(1, Math.max(0, t.estimated_mae / maxErr)) : null
  const motionOn = animate && !prefersReducedMotion()
  return (
    <motion.button
      type="button"
      className="batch-cards-tile"
      aria-pressed={active}
      title={t.reason}
      onClick={() => onPick(t.position)}
      initial={motionOn ? { opacity: 0, y: 8 } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay: (index * step) / 1000, ease: 'easeOut' }}
    >
      <span className="batch-cards-top">
        <span className="batch-cards-pos">#{t.position}</span>
        <span className={exploration ? 'chip outline' : 'tag dark'}>{exploration ? 'Exploration' : 'Policy'}</span>
      </span>
      <span className="batch-cards-sym truncate">{t.symbol || `target ${t.index}`}</span>
      {t.key && <span className="batch-cards-key truncate">{t.key}</span>}
      {metric && <span className="batch-cards-metric tnum truncate">{metric}</span>}
      {bar !== null && (
        <span className="batch-cards-bar" aria-hidden="true" title="Estimated error relative to the largest in this batch">
          <span style={{ width: `${bar * 100}%` }} />
        </span>
      )}
    </motion.button>
  )
}

function BatchInspector({ t, onClose }: { t: BatchTarget; onClose: () => void }) {
  return (
    <section className="tile batch-cards-inspector" aria-label={`Recorded signals for position ${t.position}`}>
      <div className="batch-cards-inspector-head">
        <div className="stack" style={{ gap: 2 }}>
          <span className="label-micro">#{t.position} · {isExploration(t.reason) ? 'Exploration' : 'Policy'}</span>
          <span className="batch-cards-inspector-title">
            {t.symbol || `target ${t.index}`}
            {t.key && <span className="xs muted"> {t.key}</span>}
          </span>
        </div>
        <button type="button" className="btn btn-outline sm" onClick={onClose}>Close</button>
      </div>
      <dl className="batch-cards-signals">
        <div className="batch-cards-signal batch-cards-signal-wide">
          <dt>Selection reason</dt>
          <dd>{t.reason}</dd>
        </div>
        {SIGNALS.map(s => (
          <div key={s.key} className="batch-cards-signal">
            <dt>{s.name}</dt>
            <dd className="tnum">{signalValue(t, s.key)}</dd>
            <small className="xs muted">{s.meaning}</small>
          </div>
        ))}
      </dl>
    </section>
  )
}

export function BatchCards() {
  const { state, shown, stage, traceRound, selectedRound, details, loadDetail, error } = useSim()
  // While the backend computes, the round in flight is traceRound; otherwise follow the selection.
  const n = stage === 'computing' ? traceRound : (selectedRound ?? (traceRound || shown))
  const detail = n > 0 ? details[n] : undefined
  const batch = useMemo(() => [...(detail?.batch ?? [])].sort((a, b) => a.position - b.position), [detail])
  const maxErr = useMemo(() => Math.max(0, ...batch.map(t => (isNum(t.estimated_mae) ? t.estimated_mae : 0))), [batch])
  const [pick, setPick] = useState<{ round: number; position: number } | null>(null)
  const picked = pick && pick.round === n ? batch.find(t => t.position === pick.position) : undefined

  // Animation trigger: playback start staggers 45 ms; a click on another round staggers 20 ms.
  const prev = useRef({ n, stage })
  const [anim, setAnim] = useState<{ id: number; step: number } | null>(null)
  useLayoutEffect(() => {
    const p = prev.current
    prev.current = { n, stage }
    if (stage === 'select' && p.stage !== 'select') setAnim(a => ({ id: (a?.id ?? 0) + 1, step: 45 }))
    else if (n !== p.n && p.n > 0 && stage !== 'computing') setAnim(a => ({ id: (a?.id ?? 0) + 1, step: 20 }))
  }, [n, stage])

  const loaded = stage !== 'computing' && detail !== undefined
  useEffect(() => {
    if (n > 0 && stage !== 'computing' && !details[n] && state && n <= state.status.round) void loadDetail(n)
  }, [n, stage, details, state, loadDetail])

  useEffect(() => {
    if (!picked) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setPick(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [picked])

  const title = n > 0 ? `Round ${n} · acquired batch` : 'Acquired batch'
  let body
  if (n <= 0) {
    body = <Empty title="Run a round to see its batch" />
  } else if (stage === 'computing') {
    body = (
      <>
        <div className="batch-cards-grid" aria-hidden="true">
          {Array.from({ length: 20 }, (_, i) => <span key={i} className="batch-cards-skel" />)}
        </div>
        <p className="xs muted" role="status">Backend is choosing this batch…</p>
      </>
    )
  } else if (!loaded) {
    body = error
      ? <Notice tone="bad">{error}</Notice>
      : <Loading label={`Loading round ${n} batch…`} />
  } else {
    const greedy = batch.filter(t => !isExploration(t.reason)).length
    body = (
      <>
        <div className="batch-cards-grid" key={anim?.id ?? 0}>
          {batch.map((t, i) => (
            <BatchTile key={t.position} t={t} index={i} maxErr={maxErr} animate={anim !== null} step={anim?.step ?? 0}
              active={picked?.position === t.position} onPick={p => setPick(cur => cur && cur.round === n && cur.position === p ? null : { round: n, position: p })} />
          ))}
        </div>
        <p className="xs muted batch-cards-legend">
          <span>greedy {greedy}</span> · <span>exploration {batch.length - greedy}</span> · <span>ordered by acquisition position</span>
        </p>
        {picked && <BatchInspector t={picked} onClose={() => setPick(null)} />}
      </>
    )
  }

  return <Card title={title} tour="batch-cards" className="batch-cards">{body}</Card>
}
