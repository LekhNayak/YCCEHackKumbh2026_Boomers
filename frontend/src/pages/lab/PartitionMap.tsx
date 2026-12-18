import { useMemo, type ReactNode } from 'react'
import type { Partition, RoundSummary } from '../../api/types'
import { Card, Empty } from '../../components/ui'
import { useApp } from '../../state/app'
import { useSim } from '../../state/sim'
import './PartitionMap.css'

const W = 640
const PITCH = 9
const R = 3
const TOP = 32                  // dots start below the cluster label band
const PROTECTED_H = 64

interface Box { x: number; w: number }
const LABELLED: Box = { x: 8, w: 200 }
const POOL: Box = { x: 224, w: 236 }
const HELD: Box = { x: 476, w: 156 }
const NO_ROUNDS: RoundSummary[] = []

const cols = (b: Box) => Math.floor((b.w - 12) / PITCH)
const rowsFor = (b: Box, n: number) => Math.ceil(n / cols(b))
function slot(b: Box, i: number): [number, number] {
  const c = cols(b)
  return [b.x + 6 + PITCH / 2 + (i % c) * PITCH, TOP + PITCH / 2 + Math.floor(i / c) * PITCH]
}

interface Index {
  roundOf: Map<number, number>   // row -> round that acquired it
  slotOf: Map<number, number>    // row -> position in the labelled cluster (initial first, then by round)
  cap: number                    // labelled slots drawn, never fewer than the final budget
}

function indexPartition(part: Partition, rounds: RoundSummary[], budget: number): Index {
  const roundOf = new Map<number, number>()
  const slotOf = new Map<number, number>()
  let next = 0
  for (const row of part.initial) slotOf.set(row, next++)
  for (const r of [...rounds].sort((a, b) => a.round - b.round)) {
    for (const row of r.indices) { roundOf.set(row, r.round); slotOf.set(row, next++) }
  }
  return { roundOf, slotOf, cap: Math.max(budget, next) }
}

function Cell({ pos, dot, ring = false, pulse = false }: { pos: [number, number]; dot: string; ring?: boolean; pulse?: boolean }) {
  return (
    <g className="pm-cell" style={{ transform: `translate(${pos[0]}px, ${pos[1]}px)` }}>
      {pulse && <circle r={R} className="pm-pulse" />}
      <circle r={R} className={`pm-dot ${dot}`} />
      {ring && <circle r={R + 2.5} className="pm-ring" />}
    </g>
  )
}

export function PartitionMap() {
  const { config } = useApp()
  const { state, mode, shown, stage, traceRound } = useSim()
  const part = state?.partition
  const rounds = state?.rounds ?? NO_ROUNDS
  const budget = config ? config.fixed.initial + config.fixed.batch * config.fixed.rounds : 0
  const idx = useMemo(() => (part ? indexPartition(part, rounds, budget) : null), [part, rounds, budget])

  if (!part || !idx) {
    return (
      <Card tour="partition-map" title="What the learner knows">
        <p className="xs muted">Labelled targets, remaining candidates and the locked final partition.</p>
        <Empty title="Initialize a run to see the partition" />
      </Card>
    )
  }

  // Reveal rules: a round moves once shown reaches it, or during its update/evaluate stage.
  // Picks are highlighted in place during select/oracle, and nothing is marked while computing.
  const advancing = stage === 'update' || stage === 'evaluate'
  const picking = stage === 'select' || stage === 'oracle'
  const revealed = (n: number) => shown >= n || (advancing && traceRound >= n)
  const latest = advancing && traceRound > 0 ? traceRound : shown
  const pendingRound = picking ? traceRound : 0
  const isRevealed = (row: number) => { const n = idx.roundOf.get(row); return n !== undefined && revealed(n) }

  const labelledCount = part.initial.length + rounds.reduce((s, r) => (revealed(r.round) ? s + r.indices.length : s), 0)
  const unlabelledCount = part.pool.filter(row => !isRevealed(row)).length
  const heldCount = part.evaluation.length
  const focusRound = traceRound > 0 && stage !== 'computing' ? traceRound : shown
  const newCount = rounds.find(r => r.round === focusRound)?.indices.length ?? 0
  const newLabel = picking ? `Picked for round ${traceRound}` : 'Newly acquired this round'

  const rows = Math.max(rowsFor(LABELLED, idx.cap), rowsFor(POOL, part.pool.length), rowsFor(HELD, heldCount), 1)
  const bodyBottom = TOP + rows * PITCH
  const protY = bodyBottom + 14
  const H = protY + PROTECTED_H + 30
  const summary = `Labelled ${labelledCount}, unlabelled ${unlabelledCount}, held-out ${heldCount}. ${newLabel}: ${newCount}. `
    + `Protected final partition: ${part.protected_final} rows, locked and never scored.`

  const cells: ReactNode[] = []
  part.initial.forEach((row, k) => cells.push(<Cell key={`i${row}`} pos={slot(LABELLED, k)} dot="pm-dot--initial" />))
  part.pool.forEach((row, k) => {
    const n = idx.roundOf.get(row)
    if (n !== undefined && revealed(n)) {
      cells.push(<Cell key={`p${row}`} pos={slot(LABELLED, idx.slotOf.get(row) ?? 0)} dot="pm-dot--acquired" ring={n === latest} />)
      return
    }
    const pending = n !== undefined && n === pendingRound
    cells.push(<Cell key={`p${row}`} pos={slot(POOL, k)} dot={`pm-dot--pool${pending ? ' pm-dot--pending' : ''}`} pulse={pending} />)
  })
  part.evaluation.forEach((row, k) => cells.push(<Cell key={`h${row}`} pos={slot(HELD, k)} dot="pm-dot--held" />))
  for (let k = labelledCount; k < idx.cap; k++) cells.push(<Cell key={`s${k}`} pos={slot(LABELLED, k)} dot="pm-dot--slot" />)

  return (
    <Card tour="partition-map" title="What the learner knows"
      aside={mode === 'replay' ? <span className="chip warn">REPLAY</span> : undefined}>
      <p className="xs muted">Labelled targets, remaining candidates and the locked final partition.</p>
      <svg className="pm-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={summary}>
        {([[LABELLED, 'Labelled'], [POOL, 'Unlabelled candidates'], [HELD, 'Held-out evaluation']] as const).map(([b, name]) => (
          <g key={name}>
            <rect className="pm-frame" x={b.x} y={2} width={b.w} height={bodyBottom} rx={12} />
            <text className="pm-cluster" x={b.x + 10} y={20}>{name}</text>
          </g>
        ))}
        {cells}
        <g className="pm-protected">
          <rect className="pm-protected-box" x={8} y={protY} width={624} height={PROTECTED_H} rx={12} />
          <g className="pm-lock" transform={`translate(24 ${protY + 20})`}>
            <rect x={0} y={6} width={14} height={11} rx={2} />
            <path d="M3 6 V3 a4 4 0 0 1 8 0 V6" />
          </g>
          <text className="pm-prot-title" x={52} y={protY + 28}>Protected final partition · locked</text>
          <text className="pm-note" x={52} y={protY + 48}>never loaded, never scored</text>
          <text className="pm-prot-count" x={616} y={protY + 40} textAnchor="end">{part.protected_final}</text>
        </g>
        <text className="pm-note" x={8} y={protY + PROTECTED_H + 20}>
          {`${part.reserved_other} validation and calibration rows: unused here`}
        </text>
      </svg>
      <ul className="pm-legend">
        <li><span className="pm-key pm-key--initial" /><span className="pm-key pm-key--acquired" />Labelled <b>{labelledCount}</b></li>
        <li><span className="pm-key pm-key--pool" />Unlabelled <b>{unlabelledCount}</b></li>
        <li><span className="pm-key pm-key--new" />{newLabel} <b>{newCount}</b></li>
        <li><span className="pm-key pm-key--held" />Held-out <b>{heldCount}</b></li>
      </ul>
    </Card>
  )
}
