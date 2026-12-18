import { beforeAll, describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { CalibrationBins, LineChart, RankedBars, Scatter, Sparkline } from './index'
import { contiguousRuns, extent, linearFit, niceTicks } from './scale'

beforeAll(() => {
  // jsdom has no matchMedia; report reduced motion so the chart draws its final state without rAF loops.
  if (!window.matchMedia) {
    window.matchMedia = (query: string) => ({
      matches: true, media: query, onchange: null,
      addListener: () => {}, removeListener: () => {}, addEventListener: () => {}, removeEventListener: () => {}, dispatchEvent: () => false,
    }) as unknown as MediaQueryList
  }
})

describe('scale helpers', () => {
  it('extent ignores null and non-finite values', () => {
    expect(extent([1, null, 5, Number.NaN, -2])).toEqual([-2, 5])
    expect(extent([null, undefined, Number.POSITIVE_INFINITY])).toBeNull()
  })

  it('niceTicks returns round steps that cover the range', () => {
    expect(niceTicks(0, 1, 5)).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(niceTicks(0.123, 0.877, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1])
    expect(niceTicks(10, 0, 5)).toEqual([0, 2.5, 5, 7.5, 10])
    const degenerate = niceTicks(5, 5, 5)
    expect(degenerate[0]).toBeLessThan(5)
    expect(degenerate[degenerate.length - 1]).toBeGreaterThan(5)
    expect(niceTicks(Number.NaN, 1)).toEqual([])
  })

  it('contiguousRuns splits at nulls so gaps are never drawn as zero', () => {
    expect(contiguousRuns([1, null, 2, 3, null, 4])).toEqual([[0], [2, 3], [5]])
    expect(contiguousRuns([null, null])).toEqual([])
  })

  it('linearFit recovers a known line and refuses degenerate input', () => {
    const fit = linearFit([{ x: 0, y: 1 }, { x: 1, y: 3 }, { x: 2, y: 5 }])
    expect(fit?.slope).toBeCloseTo(2)
    expect(fit?.intercept).toBeCloseTo(1)
    expect(linearFit([{ x: 1, y: 1 }])).toBeNull()
    expect(linearFit([{ x: 1, y: 1 }, { x: 1, y: 2 }])).toBeNull()
  })
})

describe('chart smoke tests', () => {
  it('LineChart labels its svg with the caption', () => {
    render(
      <LineChart
        caption="Test line chart"
        yLabel="PDS"
        higherIsBetter
        total={4}
        visible={3}
        series={[{ id: 'a', label: 'A', color: 'var(--c-selected)', values: [0.5, 0.6, null, 0.8] }]}
      />,
    )
    const svg = screen.getByLabelText('Test line chart')
    expect(svg.tagName.toLowerCase()).toBe('svg')
    expect(screen.getByText('PDS (higher is better)', { exact: false, selector: 'text' })).toBeInTheDocument()
  })

  it('Scatter labels its svg and says so when there are no points', () => {
    render(<Scatter caption="Test scatter" xLabel="x" yLabel="y" points={[]} />)
    expect(screen.getByLabelText('Test scatter').tagName.toLowerCase()).toBe('svg')
    expect(screen.getByText('No points', { selector: 'text' })).toBeInTheDocument()
  })

  it('Scatter with a trend line labels its svg', () => {
    render(<Scatter caption="Test scatter trend" xLabel="x" yLabel="y" trend points={[{ x: 0, y: 1 }, { x: 1, y: 2 }, { x: 2, y: 3.5 }]} />)
    expect(screen.getByLabelText('Test scatter trend').tagName.toLowerCase()).toBe('svg')
  })

  it('CalibrationBins labels its svg', () => {
    render(
      <CalibrationBins
        caption="Test calibration"
        uncertaintyLabel="Calibrated estimated MAE"
        showUncertaintyBars
        bins={[{ n: 10, mean_uncertainty: 0.2, mean_actual_mae: 0.25 }, { n: 12, mean_uncertainty: 0.3, mean_actual_mae: 0.28 }]}
      />,
    )
    expect(screen.getByLabelText('Test calibration').tagName.toLowerCase()).toBe('svg')
  })

  it('RankedBars labels its group and renders one button per row', () => {
    render(
      <RankedBars
        caption="Test ranked"
        items={[
          { key: 'g1', label: 'GENE1', sub: 'ENSG1', value: 0.12 },
          { key: 'g2', label: 'GENE2', value: -0.04, badge: 'target' },
        ]}
      />,
    )
    expect(screen.getByRole('group', { name: 'Test ranked' })).toBeInTheDocument()
    expect(screen.getAllByRole('button')).toHaveLength(2)
    expect(screen.getByText('+0.120')).toBeInTheDocument()
    expect(screen.getByText('−0.040')).toBeInTheDocument()
  })

  it('Sparkline labels its svg', () => {
    render(<Sparkline caption="Test sparkline" values={[1, null, 3, 2]} />)
    expect(screen.getByLabelText('Test sparkline').tagName.toLowerCase()).toBe('svg')
  })
})
