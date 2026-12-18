import { useId, useMemo, useRef, useState, type PointerEvent } from 'react'
import { fmt, prefersReducedMotion } from '../../lib/format'
import { ChartTip, PLOT_MARGIN, useElementWidth } from './LineChart'
import { extent, isFiniteNumber, linearFit, niceTicks } from './scale'
import type { ScatterProps, ScatterPoint } from './types'
import './charts.css'

const HIT_RADIUS = 14

export function Scatter({ points, xLabel, yLabel, height = 280, digits = 3, caption, trend }: ScatterProps) {
  const boxRef = useRef<HTMLDivElement>(null)
  const width = useElementWidth(boxRef)
  const clipId = `sc-${useId().replace(/:/g, '')}`
  const [hover, setHover] = useState<{ i: number; px: number; py: number } | null>(null)
  const reduced = prefersReducedMotion()

  const pts = useMemo(() => points.filter(p => isFiniteNumber(p.x) && isFiniteNumber(p.y)), [points])
  const sig = pts.map(p => `${p.x},${p.y}`).join(';')
  const xRange: [number, number] = extent(pts.map(p => p.x)) ?? [0, 1]
  const yRange: [number, number] = extent(pts.map(p => p.y)) ?? [0, 1]
  const xTicks = niceTicks(xRange[0], xRange[1], 5)
  const yTicks = niceTicks(yRange[0], yRange[1], 5)
  const [x0, x1] = [xTicks[0], xTicks[xTicks.length - 1]]
  const [y0, y1] = [yTicks[0], yTicks[yTicks.length - 1]]

  const plotW = Math.max(40, width - PLOT_MARGIN.left - PLOT_MARGIN.right)
  const plotH = height - PLOT_MARGIN.top - PLOT_MARGIN.bottom
  const bottom = PLOT_MARGIN.top + plotH
  const xAt = (v: number) => PLOT_MARGIN.left + ((v - x0) / (x1 - x0)) * plotW
  const yAt = (v: number) => PLOT_MARGIN.top + (1 - (v - y0) / (y1 - y0)) * plotH

  // Points fade in with a stagger; the whole group re-keys (and replays) when the data changes.
  const step = pts.length > 1 ? Math.min(30, 900 / (pts.length - 1)) : 0
  const fit = trend ? linearFit(pts) : null

  function onPointerMove(e: PointerEvent<SVGSVGElement>) {
    const box = boxRef.current?.getBoundingClientRect()
    if (!box) return
    const px = e.clientX - box.left
    const py = e.clientY - box.top
    let best = -1
    let bestD = Infinity
    pts.forEach((p, i) => {
      const d = (xAt(p.x) - px) ** 2 + (yAt(p.y) - py) ** 2
      if (d < bestD) {
        bestD = d
        best = i
      }
    })
    setHover(bestD <= HIT_RADIUS * HIT_RADIUS ? { i: best, px, py } : null)
  }

  const h = hover && pts[hover.i] ? hover : null
  const hp: ScatterPoint | undefined = h ? pts[h.i] : undefined

  return (
    <div className="chart">
      <div ref={boxRef} className="chart-box">
        <svg className="chart-svg" role="img" aria-label={caption} width={width} height={height} onPointerMove={onPointerMove} onPointerLeave={() => setHover(null)}>
          <defs>
            <clipPath id={clipId}>
              <rect x={PLOT_MARGIN.left} y={PLOT_MARGIN.top} width={plotW} height={plotH} />
            </clipPath>
          </defs>
          {yTicks.map(t => (
            <g key={`y-${t}`}>
              <line className="chart-grid" x1={PLOT_MARGIN.left} x2={PLOT_MARGIN.left + plotW} y1={yAt(t)} y2={yAt(t)} />
              <text x={PLOT_MARGIN.left - 8} y={yAt(t)} textAnchor="end" dominantBaseline="middle">{fmt(t, digits)}</text>
            </g>
          ))}
          {xTicks.map(t => (
            <text key={`x-${t}`} x={xAt(t)} y={bottom + 16} textAnchor="middle">{fmt(t, digits)}</text>
          ))}
          <line className="chart-axis" x1={PLOT_MARGIN.left} x2={PLOT_MARGIN.left + plotW} y1={bottom} y2={bottom} />
          <text x={PLOT_MARGIN.left + plotW / 2} y={height - 4} textAnchor="middle">{xLabel}</text>
          <text transform={`translate(12 ${PLOT_MARGIN.top + plotH / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
          {pts.length === 0 && (
            <text x={PLOT_MARGIN.left + plotW / 2} y={PLOT_MARGIN.top + plotH / 2} textAnchor="middle">No points</text>
          )}
          <g key={sig}>
            {pts.map((p, i) => (
              <circle
                key={i}
                cx={xAt(p.x)}
                cy={yAt(p.y)}
                r={5}
                fill="var(--c-selected)"
                fillOpacity={0.55}
                className={reduced ? undefined : 'chart-fade'}
                style={reduced ? undefined : { animationDelay: `${i * step}ms` }}
              />
            ))}
          </g>
          {fit && (
            <g clipPath={`url(#${clipId})`}>
              <line
                x1={xAt(x0)} y1={yAt(fit.intercept + fit.slope * x0)} x2={xAt(x1)} y2={yAt(fit.intercept + fit.slope * x1)}
                stroke="var(--text-subtle)" strokeWidth={1} strokeDasharray="4 4"
              />
            </g>
          )}
          {fit && <text x={PLOT_MARGIN.left + plotW - 4} y={PLOT_MARGIN.top + 12} textAnchor="end">descriptive fit</text>}
          {hp && h && <circle cx={xAt(hp.x)} cy={yAt(hp.y)} r={HIT_RADIUS / 2} fill="none" stroke="var(--line-focus)" strokeWidth={1} />}
        </svg>
        {hp && h && (
          <ChartTip x={h.px} y={h.py} width={width}>
            <div className="chart-tip__row"><span>{xLabel}</span><span className="chart-tip__value">{fmt(hp.x, digits)}</span></div>
            <div className="chart-tip__row"><span>{yLabel}</span><span className="chart-tip__value">{fmt(hp.y, digits)}</span></div>
          </ChartTip>
        )}
      </div>
      <table className="sr-only">
        <caption>{caption}</caption>
        <thead><tr><th scope="col">{xLabel}</th><th scope="col">{yLabel}</th></tr></thead>
        <tbody>
          {pts.map((p, i) => <tr key={i}><td>{fmt(p.x, digits)}</td><td>{fmt(p.y, digits)}</td></tr>)}
        </tbody>
      </table>
    </div>
  )
}
