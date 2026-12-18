import { useId, useLayoutEffect, useRef, useState } from 'react'
import { Card } from '../../components/ui'
import { useApp } from '../../state/app'
import { useSim } from '../../state/sim'
import { policyLabel } from '../../lib/format'
import { ArchNode } from './ArchNode'
import { EDGES, MEANING, activeNodes, edgeKey, edgePath, type Box } from './archGraph'
import './ArchitectureDiagram.css'

const DEFAULT_CAPTION = 'Hover or select a step to see what it does.'
const pct = (v: number) => `${Math.round(v * 100)}%`

export function ArchitectureDiagram() {
  const { config, line, stage1, evaluating } = useApp()
  const { state, stage, working } = useSim()
  const uid = useId().replace(/:/g, '')

  const cfg = state?.config ?? config?.defaults
  const fixed = state?.fixed ?? config?.fixed
  const s1Loaded = stage1.loaded && stage1.line === line
  const weights = s1Loaded ? stage1.metadata?.weights : undefined
  const mlpChip = typeof weights?.mlp === 'number' ? pct(weights.mlp) : undefined
  const kernelChip = typeof weights?.kernel === 'number' ? pct(weights.kernel) : undefined
  const showXgb = s1Loaded && stage1.name === 'phase30' && !(weights && 'xgboost' in weights)

  const active = activeNodes(stage1.loading || evaluating, stage, working)
  const [hover, setHover] = useState<string | null>(null)
  const [pin, setPin] = useState<string | null>(null)
  const nodes = useRef(new Map<string, HTMLElement>())
  const canvas = useRef<HTMLDivElement>(null)
  const [geo, setGeo] = useState<{ w: number; h: number; d: Record<string, string> }>({ w: 0, h: 0, d: {} })

  // Connectors are measured from the rendered nodes, so they follow any size change.
  useLayoutEffect(() => {
    const el = canvas.current
    if (!el) return
    const measure = () => {
      const base = el.getBoundingClientRect()
      const box = (id: string): Box | undefined => {
        const n = nodes.current.get(id)
        if (!n) return undefined
        const r = n.getBoundingClientRect()
        return {
          left: r.left - base.left, right: r.right - base.left, top: r.top - base.top, bottom: r.bottom - base.top,
          cx: r.left - base.left + r.width / 2, cy: r.top - base.top + r.height / 2,
        }
      }
      const d: Record<string, string> = {}
      for (const e of EDGES) {
        const a = box(e.from), b = box(e.to)
        if (a && b) d[edgeKey(e)] = edgePath(a, b)
      }
      setGeo({ w: el.offsetWidth, h: el.offsetHeight, d })
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    nodes.current.forEach(n => ro.observe(n))
    return () => ro.disconnect()
  }, [showXgb])

  const node = (id: string) => ({
    id, lit: active.has(id), pinned: pin === id, nodes: nodes.current, onHover: setHover,
    onPick: (x: string) => setPin(p => (p === x ? null : x)),
  })
  const caption = MEANING[hover ?? pin ?? ''] ?? DEFAULT_CAPTION

  return (
    <Card title="System architecture" tour="architecture">
      <div className="arch-scroll">
        <div className="arch-canvas" ref={canvas}>
          <svg className="arch-edges" viewBox={`0 0 ${geo.w} ${geo.h}`} aria-hidden="true" focusable="false">
            <defs>
              <marker id={`${uid}-idle`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" className="arch-arrow" />
              </marker>
              <marker id={`${uid}-lit`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" className="arch-arrow is-lit" />
              </marker>
            </defs>
            {EDGES.map(e => {
              const k = edgeKey(e)
              const d = geo.d[k]
              if (!d) return null
              const on = active.has(e.to)
              return <path key={k} d={d} className={on ? 'arch-edge is-lit' : 'arch-edge'} markerEnd={`url(#${uid}-${on ? 'lit' : 'idle'})`} />
            })}
          </svg>

          <div className="arch-top">
            <ArchNode {...node('dash')} title="Interactive Dashboard" />
            <ArchNode {...node('engine')} title="Inference Engine" />
          </div>

          <section className="arch-stage panel" aria-label="Stage 1, prediction (frozen)">
            <header className="arch-stage-head">
              <span className="label-micro">Stage 1 · Prediction (frozen)</span>
              <span className="xs muted">Trained on the full training partition</span>
            </header>
            <div className="arch-flow arch-flow--s1">
              <ArchNode {...node('s1-ckpt')} title="Frozen Phase 3.0 checkpoint" sub="Read-only, never refitted" />
              <div className="arch-fan">
                <ArchNode {...node('s1-mlp')} title="Residual MLP" chip={mlpChip} />
                <ArchNode {...node('s1-kernel')} title="Kernel Ridge" chip={kernelChip} />
                {showXgb && <ArchNode {...node('s1-xgb')} title="XGBoost · zero weight" muted />}
              </div>
              <ArchNode {...node('s1-ens')} title="Ensemble prediction" />
              <ArchNode {...node('s1-shift')} title="Expression shift output" sub="Delta vs non-targeting control" />
            </div>
          </section>

          <div className="arch-divider" aria-hidden="true" />

          <section className="arch-stage panel" aria-label="Stage 2, active learning (live)">
            <header className="arch-stage-head">
              <span className="label-micro">Stage 2 · Active learning (live)</span>
              <span className="xs muted">Refit on 300 labels, grows to 500</span>
            </header>
            <div className="arch-flow arch-flow--s2">
              <ArchNode {...node('s2-refit')} title="Live model refit" sub={fixed ? `${fixed.initial} initial labels` : undefined} />
              <ArchNode {...node('s2-unc')} title="Uncertainty estimation" />
              <ArchNode {...node('s2-div')} title="Diversity / variance reduction" />
              <ArchNode {...node('s2-round')} title="Ten-round simulation" sub={fixed ? `${fixed.rounds} rounds of ${fixed.batch}, then back to refit` : undefined} />
              <ArchNode {...node('s2-oracle')} title="Simulated Oracle" />
              <ArchNode {...node('s2-policy')} title="Acquisition policy" sub={cfg ? policyLabel(cfg.policy) : undefined} />
            </div>
          </section>
        </div>
      </div>
      <p className="xs muted">Different models, partitions and protocols: scores are never compared across stages.</p>
      <div className="arch-caption" role="note">{caption}</div>
    </Card>
  )
}
