import { describe, expect, it } from 'vitest'
import type { BenchmarkSource } from '../../api/types'
import { parseArchive } from './archive'

const benchmarkRun = {
  dataset: 'K562',
  config: { policy: 'calibrated_hybrid', model: 'phase30', split_seed: 2026, split_mode: 'grouped', random_seeds: [1, 2, 3] },
  alc_auc: { selected: 0.62, random_mean: 0.58 },
  random_mean: 0.58,
  random_sd: null,
  gain: -0.04,
  final_spearman: { raw: 0.3, calibrated: 0.4 },
}

const worseRun = {
  dataset: 'RPE1',
  alc_auc: { selected: 0.5 },
  random_mean: 0.55,
  random_sd: 0.02,
}

const calibrated = {
  K562: {
    means: { gain: 0.03, calibrated_hybrid: 0.61, hybrid: 0.612, random_mean_5: 0.58, ridge: 0.55 },
    gain_sd: 0.01,
    wins: 4,
    splits: [{ seed: 1, gain: 0.02 }, { seed: 2, gain: 0.05 }],
  },
}

describe('parseArchive: benchmark runs', () => {
  const archive = parseArchive([{ id: 'phase30_2026', path: 'x', data: [benchmarkRun, worseRun] }] as BenchmarkSource[])

  it('keeps the signed gain from the file', () => {
    expect(archive.runs[0].gain).toBe(-0.04)
  })

  it('computes gain as selected minus random mean when the file has no gain, keeping the sign', () => {
    expect(archive.runs[1].gain).toBeCloseTo(-0.05)
  })

  it('reports a null random SD as null, not zero', () => {
    expect(archive.runs[0].randomSd).toBeNull()
    expect(archive.runs[1].randomSd).toBe(0.02)
  })

  it('reads config fields and the source label', () => {
    const run = archive.runs[0]
    expect(run.dataset).toBe('K562')
    expect(run.policy).toBe('calibrated_hybrid')
    expect(run.splitSeed).toBe(2026)
    expect(run.randomSeeds).toBe(3)
    expect(run.rhoCal).toBe(0.4)
    expect(run.source).toBe('Phase 3.0, split 2026')
    expect(archive.runs[1].rhoRaw).toBeNull()
  })

  it('skips unreadable runs and reports them instead of throwing', () => {
    const mixed = parseArchive([{
      id: 'phase26_2026', path: 'x',
      data: [null, 'text', { dataset: 'K562', alc_auc: 'nope' }, { dataset: 'K562', alc_auc: { selected: 0.6 } }, worseRun],
    }] as BenchmarkSource[])
    expect(mixed.runs.map(r => r.dataset)).toEqual(['RPE1'])
    expect(mixed.skipped).toEqual(['phase26_2026[0]', 'phase26_2026[1]', 'phase26_2026[2]', 'phase26_2026[3]'])
  })

  it('reports a source whose data is not an array as skipped', () => {
    const bad = parseArchive([{ id: 'phase26_2026', path: 'x', data: { runs: [] } }] as BenchmarkSource[])
    expect(bad.runs).toEqual([])
    expect(bad.skipped).toEqual(['phase26_2026'])
  })
})

describe('parseArchive: calibrated comparison', () => {
  it('reads the per-dataset means, SD, wins and split gains', () => {
    const archive = parseArchive([{ id: 'calibrated_comparison', path: 'x', data: calibrated }] as BenchmarkSource[])
    expect(archive.skipped).toEqual([])
    expect(archive.splits).toEqual([{
      dataset: 'K562', selected: 0.61, hybrid: 0.612, random: 0.58, ridge: 0.55,
      gain: 0.03, gainSd: 0.01, wins: 4, n: 2,
      splitGains: [{ seed: 1, gain: 0.02 }, { seed: 2, gain: 0.05 }],
    }])
  })

  it('gives a null SD when gain_sd is missing and skips datasets without means', () => {
    const archive = parseArchive([{
      id: 'calibrated_comparison', path: 'x',
      data: { K562: { ...calibrated.K562, gain_sd: null }, RPE1: { wins: 1, splits: [] } },
    }] as BenchmarkSource[])
    expect(archive.splits[0].gainSd).toBeNull()
    expect(archive.skipped).toEqual(['calibrated_comparison/RPE1'])
  })

  it('reports a non-object summary as skipped', () => {
    const archive = parseArchive([{ id: 'calibrated_comparison', path: 'x', data: [1, 2] }] as BenchmarkSource[])
    expect(archive.splits).toEqual([])
    expect(archive.skipped).toEqual(['calibrated_comparison'])
  })
})
