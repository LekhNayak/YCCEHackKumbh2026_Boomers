import type { TraceStage } from '../../state/sim'

export interface EdgeSpec { from: string; to: string }

export interface Box { left: number; right: number; top: number; bottom: number; cx: number; cy: number }

export const EDGES: EdgeSpec[] = [
  { from: 'dash', to: 'engine' },
  { from: 'engine', to: 's1-ckpt' },
  { from: 'engine', to: 's2-refit' },
  { from: 's1-ckpt', to: 's1-mlp' },
  { from: 's1-ckpt', to: 's1-kernel' },
  { from: 's1-mlp', to: 's1-ens' },
  { from: 's1-kernel', to: 's1-ens' },
  { from: 's1-ens', to: 's1-shift' },
  { from: 's2-refit', to: 's2-unc' },
  { from: 's2-unc', to: 's2-div' },
  { from: 's2-div', to: 's2-policy' },
  { from: 's2-policy', to: 's2-oracle' },
  { from: 's2-oracle', to: 's2-round' },
  { from: 's2-round', to: 's2-refit' },
]

/** One plain sentence per node, shown in the caption bar. */
export const MEANING: Record<string, string> = {
  dash: 'The dashboard sends each request to the inference engine.',
  engine: 'Routes each request to the frozen predictor or the live simulation.',
  's1-ckpt': 'Frozen Phase 3.0 checkpoint, trained once on the full training partition.',
  's1-mlp': 'Residual neural network, one member of the frozen ensemble.',
  's1-kernel': 'Kernel ridge regression, the other member of the frozen ensemble.',
  's1-xgb': 'XGBoost was dropped from the frozen model and carries zero weight.',
  's1-ens': 'Weighted average of the member predictions, one row per target.',
  's1-shift': 'Ranked predicted effects against the non-targeting control, not significant genes.',
  's2-refit': 'The learner is refitted on visible labels only, never on hidden ones.',
  's2-unc': 'Estimated per-target error, used to rank targets. Not a probability.',
  's2-div': 'Favours diverse picks and variance reduction across the pool.',
  's2-policy': 'Chooses the next 20 targets from the unlabelled pool.',
  's2-oracle': 'The Simulated Oracle reveals archived labels for chosen targets only.',
  's2-round': 'Ten rounds of 20 targets; labels return to the refit each round.',
}

const STAGE1_CHAIN = ['s1-ckpt', 's1-mlp', 's1-kernel', 's1-ens', 's1-shift']

const STAGE2_STEP: Record<TraceStage, string[]> = {
  idle: [],
  // The backend runs refit, uncertainty and policy in one opaque call per round.
  computing: ['s2-refit', 's2-unc', 's2-div', 's2-policy'],
  select: ['s2-policy'],
  oracle: ['s2-oracle'],
  update: ['s2-refit'],
  evaluate: ['s2-round'],
}

/** Nodes that belong to what is running right now. Idle returns an empty set. */
export function activeNodes(stage1Busy: boolean, stage: TraceStage, working: string | null): Set<string> {
  const ids = new Set<string>()
  if (stage1Busy) STAGE1_CHAIN.forEach(id => ids.add(id))
  // The initial fit is the only live call that refits with no round in flight.
  const fitting = stage === 'idle' && !!working?.startsWith('Fitting')
  ;(fitting ? ['s2-refit'] : STAGE2_STEP[stage]).forEach(id => ids.add(id))
  if (ids.size) ids.add('engine')
  return ids
}

export const edgeKey = (e: EdgeSpec) => `${e.from}>${e.to}`

/** Connector between two measured boxes: sideways when the target sits beside the source, otherwise down or up. */
export function edgePath(a: Box, b: Box): string {
  const sideways = a.top < b.bottom && b.top < a.bottom // rows overlap: draw left to right
  if (sideways) {
    const [x1, x2] = b.cx > a.cx ? [a.right, b.left] : [a.left, b.right]
    const dx = Math.max(12, Math.abs(x2 - x1) / 2) * Math.sign(x2 - x1)
    return `M${x1} ${a.cy} C${x1 + dx} ${a.cy}, ${x2 - dx} ${b.cy}, ${x2} ${b.cy}`
  }
  if (b.cy > a.cy) {
    const dy = Math.max(12, (b.top - a.bottom) / 2)
    return `M${a.cx} ${a.bottom} C${a.cx} ${a.bottom + dy}, ${b.cx} ${b.top - dy}, ${b.cx} ${b.top}`
  }
  const dy = Math.max(12, (a.top - b.bottom) / 2)
  return `M${a.cx} ${a.top} C${a.cx} ${a.top - dy}, ${b.cx} ${b.bottom + dy}, ${b.cx} ${b.bottom}`
}
