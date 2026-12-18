import { useEffect, useState } from 'react'

export interface LoaderStep { at: number; label: string }

/** Optimistic progress: eases toward ~94% over the expected time and never stalls the eye.
 *  The parent unmounts it (or sets active=false) when the real work finishes. */
export function ProgressLoader({ active, expectedSec, steps, title, compact = false }:
  { active: boolean; expectedSec: number; steps: LoaderStep[]; title?: string; compact?: boolean }) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    if (!active) { setElapsed(0); return }
    const start = performance.now()
    const id = window.setInterval(() => setElapsed((performance.now() - start) / 1000), 150)
    return () => window.clearInterval(id)
  }, [active])
  if (!active) return null
  const pct = Math.min(94, 94 * (1 - Math.exp(-elapsed / (expectedSec * 0.55))))
  const step = [...steps].reverse().find(s => pct >= s.at) ?? steps[0]
  const left = Math.max(0, Math.round(expectedSec - elapsed))
  return (
    <div className={`progress-loader ${compact ? 'compact' : ''}`} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)} aria-label={title ?? step.label}>
      {title && <div className="progress-loader__title">{title}</div>}
      <div className="progress-loader__track"><div className="progress-loader__fill" style={{ width: `${pct}%` }} /></div>
      <div className="progress-loader__meta" aria-live="polite">
        <span>{step.label}</span>
        <span className="tnum">{Math.round(pct)}%{left > 0 ? ` · about ${left}s left` : ' · almost there'}</span>
      </div>
    </div>
  )
}
