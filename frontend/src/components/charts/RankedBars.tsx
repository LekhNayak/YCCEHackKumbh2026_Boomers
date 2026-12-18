import { fmtSigned, prefersReducedMotion } from '../../lib/format'
import { isFiniteNumber } from './scale'
import type { RankedBarsProps } from './types'
import './charts.css'

/** Diverging ranked bars. Built from buttons so each row is keyboard accessible; the bars use HTML, not SVG. */
export function RankedBars({ items, selectedKey = null, onSelect, digits = 3, caption }: RankedBarsProps) {
  const reduced = prefersReducedMotion()
  if (items.length === 0) {
    return <div className="chart-rank__empty" role="group" aria-label={caption}>No ranked items</div>
  }
  const maxAbs = Math.max(0, ...items.map(it => (isFiniteNumber(it.value) ? Math.abs(it.value) : 0))) || 1
  // Re-keyed on the item identities so the grow animation replays only when the ranking changes.
  const sig = items.map(it => it.key).join('|')

  return (
    <div className="chart-rank" role="group" aria-label={caption}>
      <div key={sig} className="chart-rank__list">
        {items.map((it, i) => {
          const selected = it.key === selectedKey
          const finite = isFiniteNumber(it.value)
          const pos = !finite || it.value >= 0
          const frac = finite ? (Math.abs(it.value) / maxAbs) * 50 : 0
          const anim = reduced ? '' : ' chart-grow-x'
          return (
            <button
              key={it.key}
              type="button"
              className={`chart-rank__row${selected ? ' is-selected' : ''}`}
              aria-pressed={selected}
              onClick={() => onSelect?.(it.key)}
            >
              <span className="chart-rank__name">
                <span className="chart-rank__label">{it.label}</span>
                {it.sub && <span className="chart-rank__sub">{it.sub}</span>}
                {it.badge && <span className="tag">{it.badge}</span>}
              </span>
              <span className="chart-rank__track">
                <span className="chart-rank__zero" />
                {finite && (
                  <span
                    className={`chart-rank__bar ${pos ? 'is-pos' : 'is-neg'}${anim}`}
                    style={pos ? { left: '50%', width: `${frac}%`, animationDelay: `${i * 25}ms` } : { right: '50%', width: `${frac}%`, animationDelay: `${i * 25}ms` }}
                  />
                )}
                <span
                  className={`chart-rank__value tnum ${pos ? 'is-pos' : 'is-neg'}`}
                  style={pos ? { left: `calc(50% + ${frac}%)` } : { right: `calc(50% + ${frac}%)` }}
                >
                  {fmtSigned(it.value, digits)}
                </span>
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}
