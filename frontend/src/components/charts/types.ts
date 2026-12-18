// Chart API shared by every page. All charts are hand-written SVG (no chart library),
// animate slowly on first draw and when data arrives, and honour prefers-reduced-motion.
export interface Series {
  id: string                    // 'selected' | 'random' | 'ridge' | 'mean' | ...
  label: string
  color: string                 // css colour, use var(--c-*) tokens
  values: (number | null)[]     // index = round (0..total-1); null = not defined (gap, never zero)
  dash?: string                 // svg stroke-dasharray, e.g. '4 4'
  width?: number                // default 2
  band?: { lo: (number | null)[]; hi: (number | null)[] }  // optional +/- spread; omit when no SD exists
}
export interface LineChartProps {
  series: Series[]
  total: number                 // number of x positions (11: round 0 baseline + rounds 1..10)
  visible: number               // x positions revealed so far (1..total); only points < visible are drawn
  digits?: number               // tooltip/axis decimals, default 3
  yLabel: string
  higherIsBetter: boolean       // shown in the axis caption: "higher is better" / "lower is better"
  marker?: number               // current round index: vertical marker line
  height?: number               // px, default 280
  xTitle?: string               // default "Round"
  xTick?: (i: number) => string // default i => String(i)
  tooltipFooter?: (i: number) => string | null   // extra line in the tooltip, e.g. "Selected − Random: +0.004"
  caption: string               // accessible description of what the chart shows
}
export interface ScatterPoint { x: number; y: number }
export interface ScatterProps {
  points: ScatterPoint[]
  xLabel: string; yLabel: string
  height?: number
  digits?: number
  caption: string
  trend?: boolean               // draw a least-squares line (descriptive only)
}
export interface CalBin { n: number; mean_uncertainty: number; mean_actual_mae: number }
export interface CalibrationBinsProps {
  bins: CalBin[]
  uncertaintyLabel: string      // e.g. 'Calibrated estimated MAE' or 'Raw spread'
  showUncertaintyBars: boolean  // false for raw spread: its scale is arbitrary, so only observed MAE is drawn
  height?: number
  caption: string
}
export interface RankedItem {
  key: string
  label: string                 // gene symbol
  sub?: string                  // gene id
  value: number                 // signed delta
  badge?: string                // e.g. 'target' for the perturbed gene itself
}
export interface RankedBarsProps {
  items: RankedItem[]           // already sorted as they should be drawn, top to bottom
  selectedKey?: string | null
  onSelect?: (key: string) => void
  digits?: number
  caption: string
}
export interface SparklineProps { values: (number | null)[]; width?: number; height?: number; color?: string; caption: string }
