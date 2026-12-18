import { motion } from 'motion/react'
import { ArrowRight, Cpu, Lock } from 'lucide-react'
import { Card, Empty, Stat } from '../../components/ui'
import { CountUp } from '../../components/CountUp'
import { useSim } from '../../state/sim'
import type { BatchTarget, RoundDetail } from '../../api/types'
import { prefersReducedMotion } from '../../lib/format'
import './OracleViz.css'

const MAX_CHIPS = 20
const LANE_PX = 40
const ROW_PX = 16

const symbolOf = (b: BatchTarget) => b.symbol ?? `target ${b.index}`

export function OracleViz() {
  const { state, shown, mode, stage, traceRound, details } = useSim()
  if (!state || mode === 'idle') {
    return (
      <Card tour="oracle" title="Simulated Oracle">
        <Empty icon={Lock} title="No round has run yet">Initialize a run to watch the Simulated Oracle reveal archived labels.</Empty>
      </Card>
    )
  }
  const fixed = state.fixed
  const n = traceRound > 0 ? traceRound : shown
  const detail: RoundDetail | undefined = n > 0 ? details[n] : undefined
  const batch = (detail?.batch ?? []).slice(0, MAX_CHIPS)
  const revealedPhase = stage === 'idle' || stage === 'oracle' || stage === 'update' || stage === 'evaluate'

  // The learner counter holds the previous count until the update stage, then rolls to the new one.
  const labelledAt = (k: number): number | null => {
    if (k <= 0) return fixed?.initial ?? null
    const known = details[k]?.labelled ?? state.rounds?.find(r => r.round === k)?.labelled
    if (known !== undefined) return known
    return fixed ? fixed.initial + fixed.batch * k : null
  }
  const beforeUpdate = stage === 'computing' || stage === 'select' || stage === 'oracle'
  const learner = labelledAt(beforeUpdate ? n - 1 : n)
  const budget = fixed ? fixed.initial + fixed.batch * fixed.rounds : undefined
  const travel = stage === 'oracle' && !prefersReducedMotion()
  const dash = '—'

  return (
    <Card tour="oracle" title="Simulated Oracle">
      <div className="oracle-flow">
        <div className="oracle-col">
          <span className="label-micro">Selected targets</span>
          <div className="oracle-chips">
            {batch.length === 0
              ? <span className="xs faint">{stage === 'computing' ? 'Waiting for the backend' : 'No batch yet'}</span>
              : batch.map(b => <span key={b.index} className="oracle-chip">{symbolOf(b)}</span>)}
          </div>
        </div>
        <div className="oracle-lane" aria-hidden="true">
          {travel && batch.map((b, i) => (
            <motion.span key={`${n}-${b.index}`} className="oracle-travel" style={{ top: (i % 5) * ROW_PX }}
              initial={{ x: 0, opacity: 1 }} animate={{ x: LANE_PX, opacity: 0 }}
              transition={{ delay: i * 0.07, duration: 0.55, ease: 'easeIn' }}>
              {symbolOf(b)}
            </motion.span>
          ))}
        </div>
        <div className={`oracle-box oracle-box--oracle${stage === 'oracle' ? ' is-flash' : ''}`}>
          <Lock size={14} aria-hidden="true" />
          <span>Simulated Oracle · archived labels</span>
        </div>
        <ArrowRight size={14} className="oracle-arrow" aria-hidden="true" />
        <div className="oracle-box oracle-box--learner">
          <Cpu size={14} aria-hidden="true" />
          <span className="label-micro">Learner</span>
          <b className="big-num"><CountUp value={learner} /></b>
          <span className="xs faint">labelled</span>
        </div>
      </div>
      <div className="oracle-stats" aria-live="polite">
        <Stat label="Selected" value={detail ? detail.batch.length : dash} />
        <Stat label="Responses revealed" value={revealedPhase && detail ? (detail.oracle?.labels_revealed ?? detail.batch.length) : dash} sub="this arm, cumulative" />
        <Stat label="Newly labelled" value={revealedPhase && detail ? detail.newly_labelled : dash} />
        <Stat label="Cumulative labelled budget" value={learner ?? dash} sub={budget !== undefined ? `of ${budget}` : undefined} />
      </div>
      <p className="xs faint">Retrospective simulation: no wet-lab experiment is run.</p>
    </Card>
  )
}
