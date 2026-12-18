import { useEffect, useRef, useState } from 'react'
import { animate } from 'motion'
import { prefersReducedMotion } from '../lib/format'

/** Rolls a number to its new value. Null renders "n/a" immediately. */
export function CountUp({ value, digits = 0, duration = 0.6, prefix = '', suffix = '' }:
  { value: number | null | undefined; digits?: number; duration?: number; prefix?: string; suffix?: string }) {
  const [shown, setShown] = useState<number | null>(value ?? null)
  const from = useRef(value ?? 0)
  useEffect(() => {
    if (value === null || value === undefined || !Number.isFinite(value)) { setShown(null); return }
    if (prefersReducedMotion()) { setShown(value); from.current = value; return }
    const c = animate(from.current, value, { duration, ease: 'easeOut', onUpdate: v => { from.current = v; setShown(v) } })
    return () => c.stop()
  }, [value, duration])
  if (shown === null) return <span className="tnum">n/a</span>
  return <span className="tnum">{prefix}{shown.toFixed(digits)}{suffix}</span>
}
