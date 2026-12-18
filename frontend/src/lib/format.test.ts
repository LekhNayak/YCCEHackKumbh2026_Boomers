import { describe, expect, it } from 'vitest'
import { METRICS, armLabel, fmt, fmtSigned, isExploration, metricMeta, modelLabel, policyLabel } from './format'

describe('fmt', () => {
  it('shows missing or non-finite numbers as n/a, never as 0', () => {
    expect(fmt(null)).toBe('n/a')
    expect(fmt(undefined)).toBe('n/a')
    expect(fmt(Number.NaN)).toBe('n/a')
    expect(fmt(Number.POSITIVE_INFINITY)).toBe('n/a')
  })

  it('formats finite numbers with 3 decimals by default, zero included', () => {
    expect(fmt(0)).toBe('0.000')
    expect(fmt(0.5)).toBe('0.500')
    expect(fmt(0.12345, 2)).toBe('0.12')
  })
})

describe('fmtSigned', () => {
  it('shows missing or non-finite numbers as n/a', () => {
    expect(fmtSigned(null)).toBe('n/a')
    expect(fmtSigned(undefined)).toBe('n/a')
    expect(fmtSigned(Number.NaN)).toBe('n/a')
  })

  it('prefixes positives with +, negatives with the real minus sign U+2212', () => {
    expect(fmtSigned(0.25)).toBe('+0.250')
    expect(fmtSigned(-0.25)).toBe('−0.250')
    expect(fmtSigned(-0.25).charCodeAt(0)).toBe(0x2212)
    expect(fmtSigned(0)).toBe('0.000')
  })
})

describe('armLabel', () => {
  it('names the selected arm after its policy, or falls back when no policy is given', () => {
    expect(armLabel('selected', 'calibrated_hybrid')).toBe('Calibrated Hybrid')
    expect(armLabel('selected')).toBe('Selected policy')
  })

  it('labels random arms by seed and the baselines by name', () => {
    expect(armLabel('random:3')).toBe('Random · seed 3')
    expect(armLabel('ridge')).toBe('Ridge-Linear')
    expect(armLabel('mean')).toBe('Perturbation-Mean')
  })

  it('passes unknown arms through unchanged', () => {
    expect(armLabel('custom_arm')).toBe('custom_arm')
  })
})

describe('label fallbacks', () => {
  it('maps known policy and model ids to labels and returns unknown ids unchanged', () => {
    expect(policyLabel('uncertainty')).toBe('Uncertainty')
    expect(policyLabel('new_policy')).toBe('new_policy')
    expect(modelLabel('kernel')).toBe('Kernel Ridge')
    expect(modelLabel('new_model')).toBe('new_model')
  })
})

describe('isExploration', () => {
  it('recognises the two uniform-random reasons only', () => {
    expect(isExploration('uniform exploration')).toBe(true)
    expect(isExploration('uniform random sample')).toBe(true)
    expect(isExploration('highest uncertainty')).toBe(false)
    expect(isExploration('')).toBe(false)
  })
})

describe('METRICS', () => {
  it('states the direction of each metric', () => {
    expect(metricMeta('pds').higherIsBetter).toBe(true)
    expect(metricMeta('mae').higherIsBetter).toBe(false)
    expect(metricMeta('des_surrogate').higherIsBetter).toBe(true)
    expect(metricMeta('delta_pearson_degs').higherIsBetter).toBe(true)
  })

  it('flags the two proxies and only the two proxies', () => {
    expect(METRICS.filter(m => m.proxy).map(m => m.key).sort()).toEqual(['delta_pearson_degs', 'des_surrogate'])
    expect(metricMeta('pds').proxy).toBe(false)
    expect(metricMeta('mae').proxy).toBe(false)
  })
})
