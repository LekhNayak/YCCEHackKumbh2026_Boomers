import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode, type RefObject } from 'react'
import { fmt, prefersReducedMotion } from '../../lib/format'
import { clamp, contiguousRuns, extent, isFiniteNumber, niceTicks } from './scale'
import type { LineChartProps, Series } from './types'
import './charts.css'

/** Plot margins in px: y tick labels and caption on the left, x ticks and title below. */
export const PLOT_MARGIN = { left: 76, right: 16, top: 16, bottom: 40 }

/** Measures the element's width with a ResizeObserver. Falls back to `fallback` when unmeasured (e.g. jsdom). */
export function useElementWidth(ref: RefObject<HTMLElement>, fallback = 640): number {
  const [measured, setMeasured] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = () => setMeasured(el.clientWidth)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [ref])
  return measured > 0 ? measured : fallback
}

/** Absolutely positioned tooltip card; sits on the pointer and flips to the left near the right edge. */
export function ChartTip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  const flip = x > width / 2
  return (
    <div className="chart-tip" style={{ left: flip ? x - 14 : x + 14, top: y - 12, transform: flip ? 'translateX(-100%)' : undefined }}>
      {children}
    </div>
  )
}

interface Hover { i: number; px: number; py: number }

/** Animated 0..target frontier (x index). First draw 1200 ms, one new point 1400 ms, bigger jumps 900 ms; shrinking is instant. */
function useFrontier(target: number): number {
  const reduced = prefersReducedMotion()
  const [value, setValue] = useState(() => (reduced ? target : 0))
  const current = useRef(value)
  useEffect(() => {
    const from = current.current
    if (reduced || target <= from) {
      current.current = target
      setValue(target)
      return
    }
    const dur = from === 0 ? 1200 : target - from <= 1 ? 1400 : 900
    const start = performance.now()
    let raf = 0
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / dur)
      const v = from + (target - from) * (1 - (1 - t) ** 3)
      current.current = v
      setValue(v)
      if (t < 1) raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [target, reduced])
  return value
}

/** y range over the drawn values (lines and bands), 12% padding, never shrinking while `prev` holds. */
function yRange(ext: [number, number], prev: [number, number] | null): [number, number] {
  const [lo0, hi0] = ext
  const maxAbs = Math.max(Math.abs(lo0), Math.abs(hi0))
  // Minimum span of 20% of the peak value: small differences are not zoomed in on.
  const span = Math.max(hi0 - lo0, maxAbs > 0 ? 0.2 * maxAbs : 1)
  const mid = (lo0 + hi0) / 2
  let lo = mid - span / 2 - 0.12 * span
  let hi = mid + span / 2 + 0.12 * span
  if (prev) {
    lo = Math.min(lo, prev[0])
    hi = Math.max(hi, prev[1])
  }
  const ticks = niceTicks(lo, hi, 5)
  return ticks.length ? [ticks[0], ticks[ticks.length - 1]] : [lo, hi]
}

function drawnExtent(series: Series[], visible: number): [number, number] | null {
  const vals: (number | null)[] = []
  for (const s of series) {
    for (let i = 0; i < visible; i++) {
      vals.push(s.values[i] ?? null, s.band?.lo[i] ?? null, s.band?.hi[i] ?? null)
    }
  }
  return extent(vals)
}

/** Better values first (per higherIsBetter), n/a last. */
function rankCompare(a: number | null, b: number | null, higherIsBetter: boolean): number {
  if (isFiniteNumber(a) && isFiniteNumber(b)) return higherIsBetter ? b - a : a - b
  if (isFiniteNumber(a)) return -1
  if (isFiniteNumber(b)) return 1
  return 0
}

function SeriesPaths({ s, visible, xAt, yAt, dimmed }: {
  s: Series; visible: number; xAt: (i: number) => number; yAt: (v: number) => number; dimmed: boolean
}) {
  const vals = Array.from({ length: visible }, (_, i) => s.values[i] ?? null)
  const band = s.band
  const bandOk = band ? Array.from({ length: visible }, (_, i) => (isFiniteNumber(band.lo[i]) && isFiniteNumber(band.hi[i]) ? 0 : null)) : []
  return (
    <g opacity={dimmed ? 0.25 : 1} style={{ transition: 'opacity 200ms' }}>
      {band && contiguousRuns(bandOk).map((run, k) => {
        const upper = run.map(i => `${xAt(i)},${yAt(band.hi[i] as number)}`)
        const lower = run.slice().reverse().map(i => `${xAt(i)},${yAt(band.lo[i] as number)}`)
        return <polygon key={`band-${k}`} points={[...upper, ...lower].join(' ')} fill={s.color} fillOpacity={0.12} stroke="none" />
      })}
      {contiguousRuns(vals).map((run, k) => (
        <polyline
          key={`line-${k}`}
          points={run.map(i => `${xAt(i)},${yAt(vals[i] as number)}`).join(' ')}
          fill="none"
          stroke={s.color}
          strokeWidth={s.width ?? 2}
          strokeDasharray={s.dash}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
      {vals.map((v, i) => (isFiniteNumber(v) ? <circle key={i} cx={xAt(i)} cy={yAt(v)} r={3} fill={s.color} stroke="var(--surface-page)" strokeWidth={1} /> : null))}
    </g>
  )
}

export function LineChart({
  series, total, visible, digits = 3, yLabel, higherIsBetter, marker, height = 280,
  xTitle = 'Round', xTick = (i: number) => String(i), tooltipFooter, caption,
}: LineChartProps) {
  const boxRef = useRef<HTMLDivElement>(null)
  const width = useElementWidth(boxRef)
  const clipId = `lc-${useId().replace(/:/g, '')}`
  const [hover, setHover] = useState<Hover | null>(null)
  const [focusId, setFocusId] = useState<string | null>(null)

  const shown = clamp(visible, 1, Math.max(1, total))
  const frontier = useFrontier(shown - 1)

  // The y domain is kept in a ref so it only expands while the series identity holds.
  const sig = series.map(s => s.id).join('|')
  const domainRef = useRef<{ sig: string; dom: [number, number] } | null>(null)
  const prev = shown > 1 && domainRef.current?.sig === sig ? domainRef.current.dom : null
  const ext = drawnExtent(series, shown)
  const dom: [number, number] = ext ? yRange(ext, prev) : prev ?? [0, 1]
  domainRef.current = { sig, dom }

  const ticks = niceTicks(dom[0], dom[1], 5)
  const plotW = Math.max(40, width - PLOT_MARGIN.left - PLOT_MARGIN.right)
  const plotH = height - PLOT_MARGIN.top - PLOT_MARGIN.bottom
  const xAt = (i: number) => PLOT_MARGIN.left + (total > 1 ? (i / (total - 1)) * plotW : plotW / 2)
  const yAt = (v: number) => PLOT_MARGIN.top + (1 - (v - dom[0]) / (dom[1] - dom[0])) * plotH
  const bottom = PLOT_MARGIN.top + plotH
  const stride = Math.max(1, Math.ceil(44 / (plotW / Math.max(1, total - 1))))

  const h = hover && hover.i < shown ? hover : null
  const rows = h
    ? series.map(s => ({ s, v: s.values[h.i] ?? null })).sort((a, b) => rankCompare(a.v, b.v, higherIsBetter))
    : []
  const footer = h && tooltipFooter ? tooltipFooter(h.i) : null
  const primary = focusId ?? series[0]?.id
  const ordered = [...series.filter(s => s.id !== primary), ...series.filter(s => s.id === primary)]

  function onPointerMove(e: PointerEvent<SVGSVGElement>) {
    const box = boxRef.current?.getBoundingClientRect()
    if (!box) return
    const px = e.clientX - box.left
    const i = clamp(Math.round(((px - PLOT_MARGIN.left) / plotW) * (total - 1)), 0, shown - 1)
    setHover({ i, px, py: e.clientY - box.top })
  }

  function onKeyDown(e: KeyboardEvent<SVGSVGElement>) {
    if (e.key === 'Escape') return setHover(null)
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
    e.preventDefault()
    const i = clamp((h ? h.i : shown - 1) + (e.key === 'ArrowRight' ? 1 : -1), 0, shown - 1)
    setHover({ i, px: xAt(i), py: PLOT_MARGIN.top + 8 })
  }

  return (
    <div className="chart">
      <div className="chart-legend">
        {series.map(s => (
          <span key={s.id} className="chart-legend__item" onMouseEnter={() => setFocusId(s.id)} onMouseLeave={() => setFocusId(null)}>
            <i className="chart-legend__swatch" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
      <div ref={boxRef} className="chart-box">
        <svg
          className="chart-svg"
          role="img"
          aria-label={caption}
          tabIndex={0}
          width={width}
          height={height}
          onPointerMove={onPointerMove}
          onPointerLeave={() => setHover(null)}
          onKeyDown={onKeyDown}
          onFocus={() => setHover({ i: shown - 1, px: xAt(shown - 1), py: PLOT_MARGIN.top + 8 })}
          onBlur={() => setHover(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={0} y={0} width={xAt(frontier) + 6} height={height} />
            </clipPath>
          </defs>
          {ticks.map(t => (
            <g key={`y-${t}`}>
              <line className="chart-grid" x1={PLOT_MARGIN.left} x2={PLOT_MARGIN.left + plotW} y1={yAt(t)} y2={yAt(t)} />
              <text x={PLOT_MARGIN.left - 8} y={yAt(t)} textAnchor="end" dominantBaseline="middle">{fmt(t, digits)}</text>
            </g>
          ))}
          <line className="chart-axis" x1={PLOT_MARGIN.left} x2={PLOT_MARGIN.left + plotW} y1={bottom} y2={bottom} />
          {Array.from({ length: total }, (_, i) => i).filter(i => i % stride === 0).map(i => (
            <text key={`x-${i}`} x={xAt(i)} y={bottom + 16} textAnchor="middle">{xTick(i)}</text>
          ))}
          <text x={PLOT_MARGIN.left + plotW / 2} y={height - 4} textAnchor="middle">{xTitle}</text>
          <text transform={`translate(12 ${PLOT_MARGIN.top + plotH / 2}) rotate(-90)`} textAnchor="middle">
            {`${yLabel} (${higherIsBetter ? 'higher' : 'lower'} is better)`}
          </text>
          <g clipPath={`url(#${clipId})`}>
            {ordered.map(s => (
              <SeriesPaths key={s.id} s={s} visible={shown} xAt={xAt} yAt={yAt} dimmed={focusId !== null && s.id !== focusId} />
            ))}
          </g>
          {marker !== undefined && marker >= 0 && marker < total && (
            <g>
              <line className="chart-marker" x1={xAt(marker)} x2={xAt(marker)} y1={PLOT_MARGIN.top} y2={bottom} />
              <text x={xAt(marker) + (marker > total * 0.8 ? -4 : 4)} y={PLOT_MARGIN.top + 10} textAnchor={marker > total * 0.8 ? 'end' : 'start'}>{`${xTitle} ${xTick(marker)}`}</text>
            </g>
          )}
          {h && <line className="chart-hairline" x1={xAt(h.i)} x2={xAt(h.i)} y1={PLOT_MARGIN.top} y2={bottom} />}
        </svg>
        {h && (
          <ChartTip x={h.px} y={h.py} width={width}>
            <div className="chart-tip__title">{`${xTitle} ${xTick(h.i)}`}</div>
            {rows.map(({ s, v }) => (
              <div key={s.id} className="chart-tip__row">
                <i className="chart-tip__swatch" style={{ background: s.color }} />
                <span>{s.label}</span>
                <span className="chart-tip__value">{fmt(v, digits)}</span>
              </div>
            ))}
            {footer && <div className="chart-tip__foot">{footer}</div>}
          </ChartTip>
        )}
      </div>
      <table className="sr-only">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">{xTitle}</th>
            {series.map(s => <th key={s.id} scope="col">{s.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: shown }, (_, i) => (
            <tr key={i}>
              <th scope="row">{xTick(i)}</th>
              {series.map(s => <td key={s.id}>{fmt(s.values[i] ?? null, digits)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
