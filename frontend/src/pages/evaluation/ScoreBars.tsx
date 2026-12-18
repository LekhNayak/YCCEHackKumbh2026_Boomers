import { useEffect, useState } from 'react'
import { fmt, prefersReducedMotion } from '../../lib/format'

const barColor = (key: string) => key === 'mean' ? 'var(--c-mean)' : key === 'ridge' ? 'var(--c-ridge)' : 'var(--c-selected)'

export interface BarItem { key: string; label: string; value: number | null }
interface Props { title: string; note: string; items: BarItem[]; max: number; reference?: { value: number; label: string } }

/** Horizontal bars that grow over 900 ms when they mount. Values are printed beside each bar. */
export function ScoreBars({ title, note, items, max, reference }: Props) {
  return (
    <figure className="eval-bars-fig">
      <figcaption className="eval-bars-cap">
        <span className="label-micro">{title}</span>
        <span className="xs faint">{note}</span>
        {reference && <span className="eval-bar-key"><i aria-hidden />{reference.label} ({reference.value})</span>}
      </figcaption>
      <ul className="eval-bars-list" aria-label={`${title}, ${note}`}>
        {items.map(it => <BarRow key={it.key} item={it} max={max} reference={reference} />)}
      </ul>
    </figure>
  )
}

function BarRow({ item, max, reference }: { item: BarItem; max: number; reference?: { value: number; label: string } }) {
  const [grown, setGrown] = useState(prefersReducedMotion())
  useEffect(() => {
    const id = requestAnimationFrame(() => setGrown(true))
    return () => cancelAnimationFrame(id)
  }, [])
  const pct = item.value === null || max <= 0 ? 0 : Math.max(0, Math.min(100, (item.value / max) * 100))
  return (
    <li className="eval-bar">
      <span className="eval-bar-label">{item.label}</span>
      <span className="eval-bar-track">
        <span className="eval-bar-fill" style={{ width: grown ? `${pct}%` : '0%', background: barColor(item.key) }} />
        {reference && <span className="eval-bar-ref" style={{ left: `${(reference.value / max) * 100}%` }} aria-hidden />}
      </span>
      <span className="tnum">{fmt(item.value, 3)}</span>
    </li>
  )
}
