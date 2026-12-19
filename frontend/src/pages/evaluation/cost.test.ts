import { describe, expect, it } from 'vitest'
import { dollars, labelsSaved, maeReduction, netAvoided, withinNoise } from './cost'

describe('labelsSaved', () => {
  it('interpolates the round where the policy first matches Random final', () => {
    // Reaches 0.60 half-way between round 1 (0.58) and round 2 (0.62): round 1.5 of 4.
    expect(labelsSaved([0.5, 0.58, 0.62, 0.63, 0.64], 0.6, 20)).toBeCloseTo((4 - 1.5) * 20)
  })

  it('is zero when it only reaches Random final at the last round', () => {
    expect(labelsSaved([0.5, 0.55, 0.58, 0.6], 0.6, 20)).toBe(0)
  })

  it('is zero, not negative, when it never reaches Random final', () => {
    expect(labelsSaved([0.5, 0.55, 0.58, 0.59], 0.6, 20)).toBe(0)
  })

  it('returns null for an unusable curve', () => {
    expect(labelsSaved([0.5], 0.6, 20)).toBeNull()
    expect(labelsSaved([0.5, NaN, 0.7], 0.6, 20)).toBeNull()
    expect(labelsSaved([0.5, 0.6], NaN, 20)).toBeNull()
  })
})

describe('netAvoided', () => {
  it('subtracts the spot-checked share, rounded up', () => {
    expect(netAvoided(309, 10)).toEqual({ checked: 31, net: 278 })
    expect(netAvoided(100, 0)).toEqual({ checked: 0, net: 100 })
    expect(netAvoided(100, 100)).toEqual({ checked: 100, net: 0 })
  })
  it('clamps out-of-range and non-numeric percentages', () => {
    expect(netAvoided(100, 250).net).toBe(0)
    expect(netAvoided(100, -5).net).toBe(100)
    expect(netAvoided(100, NaN).net).toBe(100)
  })
})

describe('maeReduction', () => {
  it('is the share of baseline error removed', () => {
    expect(maeReduction(0.08, 0.1)).toBeCloseTo(0.2)
    expect(maeReduction(0.12, 0.1)).toBeCloseTo(-0.2)
  })
  it('is null for a zero or missing baseline', () => {
    expect(maeReduction(0.1, 0)).toBeNull()
    expect(maeReduction(0.1, NaN)).toBeNull()
  })
})

describe('dollars', () => {
  it('stays null until a rate is given', () => {
    expect(dollars(300, null)).toBeNull()
    expect(dollars(300, 1000)).toBe(300000)
    expect(dollars(300, -5)).toBeNull()
  })
})

describe('withinNoise', () => {
  it('flags gaps smaller than the Random seed SD, and unknown SD', () => {
    expect(withinNoise(0.003, 0.0036)).toBe(true)
    expect(withinNoise(0.01, 0.0036)).toBe(false)
    expect(withinNoise(0.01, null)).toBe(true)
  })
})
