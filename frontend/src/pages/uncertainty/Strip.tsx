import { fmt } from '../../lib/format'

interface StripProps {
  min: number
  max: number
  quantiles: number[]
  value: number
  caption: string
}

const W = 300
const H = 28
const PAD = 6

/** Population quantiles as ticks on a min..max axis, with the target's value as a bold marker. */
export function Strip({ min, max, quantiles, value, caption }: StripProps) {
  const span = max - min
  const x = (v: number) => {
    if (!(span > 0)) return W / 2
    const t = (Math.min(max, Math.max(min, v)) - min) / span
    return PAD + t * (W - 2 * PAD)
  }
  return (
    <div className="unc-strip">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} preserveAspectRatio="none" role="img" aria-label={caption}>
        <line className="unc-strip-axis" x1={PAD} x2={W - PAD} y1={H - 8} y2={H - 8} />
        {quantiles.filter(Number.isFinite).map((q, i) => (
          <line key={i} className="unc-strip-tick" x1={x(q)} x2={x(q)} y1={H - 14} y2={H - 8} />
        ))}
        <line className="unc-strip-marker" x1={x(value)} x2={x(value)} y1={3} y2={H - 4} />
      </svg>
      <div className="unc-strip-scale xs muted">
        <span>{fmt(min, 4)}</span>
        <span>{fmt(max, 4)}</span>
      </div>
    </div>
  )
}
