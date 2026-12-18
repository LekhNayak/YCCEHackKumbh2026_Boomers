import { useRef, useState, type PointerEvent } from 'react'
import { fmt, fmtSigned, prefersReducedMotion } from '../../lib/format'
import { ChartTip, PLOT_MARGIN, useElementWidth } from './LineChart'
import { isFiniteNumber, niceTicks } from './scale'
import type { CalibrationBinsProps } from './types'
import './charts.css'

const OBSERVED = 'var(--c-selected)'
const PREDICTED = 'var(--c-random)'

export function CalibrationBins({ bins, uncertaintyLabel, showUncertaintyBars, height = 280, caption }: CalibrationBinsProps) {
  const boxRef = useRef<HTMLDivElement>(null)
  const width = useElementWidth(boxRef)
  const [hover, setHover] = useState<{ i: number; px: number; py: number } | null>(null)
  const reduced = prefersReducedMotion()

  const maxValue = Math.max(0, ...bins.map(b => (isFiniteNumber(b.mean_actual_mae) ? b.mean_actual_mae : 0)),
    ...(showUncertaintyBars ? bins.map(b => (isFiniteNumber(b.mean_uncertainty) ? b.mean_uncertainty : 0)) : []))
  // The y axis always starts at zero so bar heights are not exaggerated.
  const yTicks = niceTicks(0, maxValue * 1.08 || 1, 4)
  const yMax = yTicks[yTicks.length - 1] ?? 1

  const plotW = Math.max(40, width - PLOT_MARGIN.left - PLOT_MARGIN.right)
  const plotH = height - PLOT_MARGIN.top - PLOT_MARGIN.bottom
  const bottom = PLOT_MARGIN.top + plotH
  const band = bins.length ? plotW / bins.length : plotW
  const barW = Math.min(28, band * 0.35)
  const centre = (i: number) => PLOT_MARGIN.left + (i + 0.5) * band
  const yAt = (v: number) => PLOT_MARGIN.top + (1 - v / yMax) * plotH
  const barTop = (v: number) => (isFiniteNumber(v) ? yAt(v) : bottom)
  const barH = (v: number) => (isFiniteNumber(v) ? bottom - yAt(v) : 0)
  const sig = `${showUncertaintyBars}|${bins.map(b => `${b.n}:${b.mean_uncertainty}:${b.mean_actual_mae}`).join('|')}`

  function onPointerMove(e: PointerEvent<SVGSVGElement>) {
    const box = boxRef.current?.getBoundingClientRect()
    if (!box || !bins.length) return
    const px = e.clientX - box.left
    const i = Math.min(bins.length - 1, Math.max(0, Math.floor((px - PLOT_MARGIN.left) / band)))
    setHover({ i, px, py: e.clientY - box.top })
  }

  const h = hover && bins[hover.i] ? hover : null
  const bin = h ? bins[h.i] : undefined

  return (
    <div className="chart">
      <div className="chart-legend">
        <span className="chart-legend__item"><i className="chart-legend__swatch" style={{ background: OBSERVED }} />Observed MAE</span>
        {showUncertaintyBars && (
          <span className="chart-legend__item"><i className="chart-legend__swatch" style={{ background: PREDICTED }} />{uncertaintyLabel}</span>
        )}
      </div>
      <div ref={boxRef} className="chart-box">
        <svg className="chart-svg" role="img" aria-label={caption} width={width} height={height} onPointerMove={onPointerMove} onPointerLeave={() => setHover(null)}>
          {yTicks.map(t => (
            <g key={`y-${t}`}>
              <line className="chart-grid" x1={PLOT_MARGIN.left} x2={PLOT_MARGIN.left + plotW} y1={yAt(t)} y2={yAt(t)} />
              <text x={PLOT_MARGIN.left - 8} y={yAt(t)} textAnchor="end" dominantBaseline="middle">{fmt(t, 3)}</text>
            </g>
          ))}
          <line className="chart-axis" x1={PLOT_MARGIN.left} x2={PLOT_MARGIN.left + plotW} y1={bottom} y2={bottom} />
          {bins.length === 0 && (
            <text x={PLOT_MARGIN.left + plotW / 2} y={PLOT_MARGIN.top + plotH / 2} textAnchor="middle">No bins</text>
          )}
          {h && <rect x={PLOT_MARGIN.left + h.i * band} y={PLOT_MARGIN.top} width={band} height={plotH} fill="var(--surface-chip)" />}
          {bins.map((_, i) => (
            <text key={`x-${i}`} x={centre(i)} y={bottom + 16} textAnchor="middle">{i + 1}</text>
          ))}
          <g key={sig}>
            {bins.map((b, i) => {
              const delay = reduced ? undefined : { animationDelay: `${i * 40}ms` }
              const cls = reduced ? undefined : 'chart-grow-y'
              const obsX = showUncertaintyBars ? centre(i) - barW - 1 : centre(i) - barW / 2
              return (
                <g key={i}>
                  <rect className={cls} style={delay} x={obsX} y={barTop(b.mean_actual_mae)} width={barW} height={barH(b.mean_actual_mae)} fill={OBSERVED} />
                  {showUncertaintyBars && (
                    <rect className={cls} style={delay} x={centre(i) + 1} y={barTop(b.mean_uncertainty)} width={barW} height={barH(b.mean_uncertainty)} fill={PREDICTED} />
                  )}
                </g>
              )
            })}
          </g>
          <text x={PLOT_MARGIN.left + plotW / 2} y={height - 4} textAnchor="middle">Uncertainty decile (low to high)</text>
          <text transform={`translate(12 ${PLOT_MARGIN.top + plotH / 2}) rotate(-90)`} textAnchor="middle">MAE (lower is better)</text>
        </svg>
        {h && bin && (
          <ChartTip x={h.px} y={h.py} width={width}>
            <div className="chart-tip__title">{`Bin ${h.i + 1}`}</div>
            <div className="chart-tip__row"><span>n</span><span className="chart-tip__value">{bin.n}</span></div>
            {showUncertaintyBars && (
              <div className="chart-tip__row"><span>{uncertaintyLabel}</span><span className="chart-tip__value">{fmt(bin.mean_uncertainty, 3)}</span></div>
            )}
            <div className="chart-tip__row"><span>Observed MAE</span><span className="chart-tip__value">{fmt(bin.mean_actual_mae, 3)}</span></div>
            {showUncertaintyBars && (
              <div className="chart-tip__row">
                <span>Observed minus predicted</span>
                <span className="chart-tip__value">{fmtSigned(isFiniteNumber(bin.mean_actual_mae) && isFiniteNumber(bin.mean_uncertainty) ? bin.mean_actual_mae - bin.mean_uncertainty : null, 3)}</span>
              </div>
            )}
          </ChartTip>
        )}
      </div>
      <table className="sr-only">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Bin</th><th scope="col">n</th>
            {showUncertaintyBars && <th scope="col">{uncertaintyLabel}</th>}
            <th scope="col">Observed MAE</th>
          </tr>
        </thead>
        <tbody>
          {bins.map((b, i) => (
            <tr key={i}>
              <th scope="row">{i + 1}</th><td>{b.n}</td>
              {showUncertaintyBars && <td>{fmt(b.mean_uncertainty, 3)}</td>}
              <td>{fmt(b.mean_actual_mae, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
