import { contiguousRuns, extent, isFiniteNumber } from './scale'
import type { SparklineProps } from './types'

/** Tiny inline trend: no axes, null values break the line, a dot marks the last defined point. */
export function Sparkline({ values, width = 120, height = 24, color = 'var(--c-selected)', caption }: SparklineProps) {
  const pad = 2
  const n = values.length
  const [lo, hi] = extent(values) ?? [0, 0]
  const x = (i: number) => pad + (n > 1 ? (i / (n - 1)) * (width - 2 * pad) : (width - 2 * pad) / 2)
  const y = (v: number) => (hi > lo ? pad + (1 - (v - lo) / (hi - lo)) * (height - 2 * pad) : height / 2)
  const last = values.reduce<number>((acc, v, i) => (isFiniteNumber(v) ? i : acc), -1)

  return (
    <svg
      role="img"
      aria-label={caption}
      viewBox={`0 0 ${width} ${height}`}
      width={width}
      height={height}
      style={{ display: 'block', maxWidth: '100%', height: 'auto', overflow: 'visible' }}
    >
      {contiguousRuns(values).filter(run => run.length > 1).map((run, k) => (
        <polyline
          key={k}
          points={run.map(i => `${x(i)},${y(values[i] as number)}`).join(' ')}
          fill="none"
          stroke={color}
          strokeWidth={1.5}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
      {last >= 0 && <circle cx={x(last)} cy={y(values[last] as number)} r={2.5} fill={color} />}
    </svg>
  )
}
