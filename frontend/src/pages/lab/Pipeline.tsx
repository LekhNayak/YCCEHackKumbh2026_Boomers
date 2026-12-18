import { useEffect, useState, type CSSProperties, type ReactNode } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Activity, Check, Database, Gauge, Layers, ListChecks, Loader2, Lock, RefreshCw, SlidersHorizontal, type LucideIcon } from 'lucide-react'
import { Card } from '../../components/ui'
import { useSim, type TraceStage } from '../../state/sim'
import type { BatchTarget, RoundDetail } from '../../api/types'
import { fmt, isExploration, policyLabel, prefersReducedMotion } from '../../lib/format'
import './Pipeline.css'

interface Step { title: string; icon: LucideIcon; why: string }
const STEPS: Step[] = [
  { title: 'Initial training set', icon: Database, why: 'The labelled targets the learner starts from.' },
  { title: 'Candidate pool', icon: Layers, why: 'Unlabelled candidates the policy may choose from.' },
  { title: 'Model evaluation', icon: Gauge, why: 'The learner scores every candidate before any label is revealed.' },
  { title: 'Acquisition policy', icon: SlidersHorizontal, why: 'The policy weighs those scores into one fixed-size batch.' },
  { title: 'Batch selection', icon: ListChecks, why: 'The batch is chosen now; its labels are not yet revealed.' },
  { title: 'Simulated Oracle', icon: Lock, why: 'The Simulated Oracle reveals archived labels for the batch.' },
  { title: 'Model update', icon: RefreshCw, why: 'The learner refits on the larger labelled set.' },
  { title: 'Evaluation', icon: Activity, why: 'The held-out panel is scored again to measure the change.' },
]

// Node indices (0-based) that are active for each backend or playback stage.
const ACTIVE: Record<TraceStage, number[]> = { idle: [], computing: [1, 2, 3], select: [2, 3, 4], oracle: [5], update: [6], evaluate: [7] }
const FIRST_ACTIVE: Record<TraceStage, number> = { idle: 0, computing: 1, select: 2, oracle: 5, update: 6, evaluate: 7 }
const CAPTION: Partial<Record<TraceStage, string>> = {
  computing: 'Candidates are scored before any label is revealed',
  oracle: 'The Simulated Oracle reveals their archived labels',
  update: 'The learner refits on the larger labelled set',
  evaluate: 'The held-out panel is scored again',
}
const BATCH_KEYS = ['estimated_mae', 'mlp_sd', 'family_gap', 'marginal_gain', 'priority_weight'] as const
const DIAG_KEYS = ['mean_distance', 'symbol_match_rate', 'random_slots'] as const
const ALL_KEYS: string[] = [...BATCH_KEYS, ...DIAG_KEYS]
const SIGNAL: Record<string, string> = {
  estimated_mae: 'estimated error', mlp_sd: 'model spread', family_gap: 'family gap', marginal_gain: 'marginal gain',
  priority_weight: 'priority weight', mean_distance: 'diversity distance', symbol_match_rate: 'name match', random_slots: 'exploration slots',
}
const nice = (k: string) => SIGNAL[k] ?? k
const has = (v: unknown) => v !== null && v !== undefined

const Value = ({ children }: { children: ReactNode }) => <span className="pipeline-value">{children}</span>

function Recorded({ batch, diag }: { batch: BatchTarget[]; diag: RoundDetail['diagnostics'] }) {
  const present: string[] = [...BATCH_KEYS.filter(k => batch.some(b => has(b[k]))), ...DIAG_KEYS.filter(k => has(diag[k]))]
  const missing = ALL_KEYS.filter(k => !present.includes(k))
  // One fixed line: the full list is a tooltip, so this card never grows with the number of signals.
  const title = `${present.map(nice).join(', ')}${missing.length ? `. Not recorded: ${missing.map(nice).join(', ')}` : ''}`
  return <Value><span title={title}>{present.length} signals scored</span></Value>
}

export function Pipeline() {
  const { state, shown, mode, stage, traceRound, details, loadDetail } = useSim()
  const [open, setOpen] = useState<number | null>(null)
  const idle = mode === 'idle'
  const inFlight = stage !== 'idle'
  const n = traceRound > 0 ? traceRound : shown
  const detail: RoundDetail | undefined = n > 0 ? details[n] : undefined
  const fixed = state?.fixed
  const pool = state?.partition?.pool.length
  const policy = state?.config?.policy
  const batch = detail?.batch ?? []
  const greedy = batch.filter(b => !isExploration(b.reason)).length
  const labelledN: number | null = detail?.labelled ?? (fixed && n > 0 ? fixed.initial + fixed.batch * n : null)
  const revealed = detail?.oracle?.labels_revealed ?? batch.length
  const reduce = prefersReducedMotion()

  // The backend keeps only what it has computed; the round being shown may need its detail fetched.
  useEffect(() => {
    if (stage === 'idle' && n > 0 && !details[n]) void loadDetail(n)
  }, [n, stage, details, loadDetail])

  const valueOf = (i: number): ReactNode => {
    switch (i) {
      case 0: return fixed ? <Value><span>{fixed.initial} labelled</span></Value> : null
      case 1: return fixed && pool !== undefined
        ? <Value><span><b className="tnum">{Math.max(pool - fixed.batch * shown, 0)}</b> unlabelled candidates</span></Value> : null
      case 2: return detail ? <Recorded batch={batch} diag={detail.diagnostics} />
        : stage === 'computing' ? <Value><span>Scored on the backend</span></Value> : null
      case 3: return policy
        ? <Value><span>{policyLabel(policy)}</span>{detail && <span>{greedy} greedy + {batch.length - greedy} exploration</span>}</Value> : null
      case 4: return detail ? <Value><span>{batch.length} targets</span></Value> : null
      case 5: return detail ? <Value><span>{revealed} responses revealed</span><span>archived labels</span></Value> : null
      case 6: return labelledN !== null ? <Value><span>refit on {labelledN} labels</span></Value> : null
      case 7: return detail ? <Value><span>PDS {fmt(detail.scores.after.pds)} · higher is better</span></Value> : null
      default: return null
    }
  }

  const baseCaption = idle ? 'Initialize a run to watch it'
    : inFlight ? (stage === 'select' ? (detail ? `The policy picks ${batch.length} targets` : 'The policy picks its targets') : (CAPTION[stage] ?? ''))
    : fixed && shown >= fixed.rounds ? 'All rounds are complete'
    : shown > 0 ? 'Press play or next to watch the next round'
    : 'Press play or next to watch round 1'

  // A clicked step explains itself in the caption line, so nothing is inserted below the grid.
  const caption = open !== null ? `${STEPS[open].title}: ${STEPS[open].why}` : baseCaption

  const aside = stage === 'computing' ? <span className="chip dark"><Loader2 size={12} className="spin" aria-hidden="true" /> Live computation · round {n}</span>
    : inFlight ? <span className="chip outline">Playback of the recorded round</span> : undefined

  return (
    <Card tour="pipeline" title="One round, step by step" aside={aside} className="pipeline-card">
      <div className="pipeline-flow">
        <ol className="pipeline-nodes">
          {STEPS.map((s, i) => {
            const Icon = s.icon
            const lit = inFlight && stage !== 'computing' && ACTIVE[stage].includes(i)
            const pulse = stage === 'computing' && ACTIVE.computing.includes(i)
            const done = stage === 'idle' ? n > 0 : i < FIRST_ACTIVE[stage]
            const muted = !lit && !pulse && !done && (idle || (n === 0 && i >= 2))
            const flow = inFlight && ACTIVE[stage].includes(i + 1)
            const className = ['pipeline-node', lit && 'is-lit', pulse && 'is-pulse', done && 'is-done', muted && 'is-muted']
              .filter(Boolean).join(' ')
            const style = { '--lit-delay': `${lit ? ACTIVE[stage].indexOf(i) * 350 : 0}ms` } as CSSProperties
            return (
              <motion.li key={s.title} className="pipeline-item"
                initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3, delay: i * 0.06, ease: 'easeOut' }}>
                <button type="button" className={className} style={style} aria-pressed={open === i}
                  onClick={() => setOpen(open === i ? null : i)}>
                  <span className="pipeline-head">
                    <Icon size={16} aria-hidden="true" />
                    <span className="pipeline-step">{i + 1}</span>
                    {done && <Check size={12} className="pipeline-check" aria-hidden="true" />}
                  </span>
                  <span className="pipeline-title">{s.title}</span>
                  {muted ? null : valueOf(i)}
                </button>
                {i < STEPS.length - 1 && (
                  <svg className={`pipeline-link${flow ? ' is-flowing' : ''}`} viewBox="0 0 20 2" aria-hidden="true">
                    <line x1="0" y1="1" x2="20" y2="1" />
                  </svg>
                )}
              </motion.li>
            )
          })}
        </ol>
      </div>
      <AnimatePresence mode="wait" initial={false}>
        <motion.p key={caption} className="pipeline-caption" aria-live="polite"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduce ? 0 : 0.2 }}>
          {caption}
        </motion.p>
      </AnimatePresence>
    </Card>
  )
}
