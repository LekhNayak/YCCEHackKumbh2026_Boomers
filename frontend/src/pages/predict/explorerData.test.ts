import { describe, expect, it } from 'vitest'
import { ApiError } from '../../api/client'
import type { AppConfig, PredictionRun, Shift } from '../../api/types'
import { bestModel, chartRows, ensembleRows, explain, memberKeys, membersAreMixture, needsCheckpoint } from './explorerData'

function shift(i: number, delta: number, is_self = false): Shift {
  return { feature_index: i, gene_id: `G${i}`, symbol: `G${i}`, delta, is_self }
}

const shifts: Shift[] = [
  shift(0, 0.9), shift(1, -0.2), shift(2, 0.5), shift(3, -0.8), shift(4, 0.1, true), shift(5, -0.05),
]

// Only the fields the helpers read are filled in; the rest is typed loosely on purpose.
const run = { shifts, final_values: [0.1, -0.9, 0.3, 0.05, 0.7, -0.4] } as unknown as PredictionRun

describe('chartRows', () => {
  it('keeps the top K positive and top K negative shifts by magnitude, ordered by |delta|', () => {
    // Positives by size: 0.9 (0), 0.5 (2), 0.1 (4, self). Negatives: -0.8 (3), -0.2 (1), -0.05 (5).
    expect(chartRows(run, 2, false)).toEqual([0, 3, 2, 1])
  })

  it('drops self shifts when asked to hide them', () => {
    expect(chartRows(run, 3, true)).toEqual([0, 3, 2, 1, 5])
  })

  it('keeps the sign of every charted delta', () => {
    const rows = chartRows(run, 3, false)
    expect(rows.filter(i => shifts[i].delta > 0).length).toBe(3)
    expect(rows.filter(i => shifts[i].delta < 0).length).toBe(3)
  })
})

describe('ensembleRows', () => {
  it('orders the charted rows by |final value| and keeps indices into shifts', () => {
    // |final| per row: 0 -> 0.1, 3 -> 0.05, 2 -> 0.3, 1 -> 0.9, so descending order is 1, 2, 0, 3
    expect(ensembleRows(run, [0, 3, 2, 1])).toEqual([1, 2, 0, 3])
  })

  it('shows at most 10 genes', () => {
    const many = { shifts: Array.from({ length: 12 }, (_, i) => shift(i, 1)), final_values: Array.from({ length: 12 }, (_, i) => i) } as unknown as PredictionRun
    const rows = ensembleRows(many, Array.from({ length: 12 }, (_, i) => i))
    expect(rows).toHaveLength(10)
    expect(rows[0]).toBe(11)
  })
})

describe('explain', () => {
  it('gives a friendly sentence for a busy ApiError', () => {
    const text = explain(new ApiError(409, 'busy', 'simulation.step is running'))
    expect(text).toBe('The backend is busy with another computation. Try again in a moment.')
  })

  it('passes other errors through their message', () => {
    expect(explain(new Error('boom'))).toBe('boom')
    expect(explain(new ApiError(500, 'error', 'server broke'))).toBe('server broke')
  })
})

// Only the fields the helpers read; the rest of AppConfig is irrelevant here.
const config = {
  prediction_models: {
    K562: [{ name: 'phase30', kind: 'phase30' }, { name: 'mean', kind: 'mean' }, { name: 'vcnext', kind: 'vcnext' }],
  },
  recommended_model: { K562: 'vcnext' },
} as unknown as AppConfig

describe('bestModel', () => {
  it('uses the ranking the server computed', () => {
    expect(bestModel(config, 'K562')).toBe('vcnext')
  })

  it('falls back to the first registered model for a line the server did not rank', () => {
    const partial = { ...config, recommended_model: {} } as unknown as AppConfig
    expect(bestModel(partial, 'K562')).toBe('phase30')
  })

  it('falls back to the default before /api/config has arrived', () => {
    expect(bestModel(null, 'K562')).toBe('phase30')
  })
})

describe('needsCheckpoint', () => {
  it('is true for a checkpoint-backed kind and false for the archive-only kinds', () => {
    expect(needsCheckpoint(config, 'K562', 'phase30')).toBe(true)
    expect(needsCheckpoint(config, 'K562', 'mean')).toBe(false)
    expect(needsCheckpoint(config, 'K562', 'vcnext')).toBe(false)
  })

  it('is false for a model the config does not list, so no warning is invented', () => {
    expect(needsCheckpoint(config, 'K562', 'nope')).toBe(false)
  })
})

describe('members', () => {
  it('keeps the ensemble pair first and takes at most two members', () => {
    const r = { members: { context_kernel: {}, mlp: {}, kernel: {} } } as unknown as PredictionRun
    expect(memberKeys(r)).toEqual(['mlp', 'kernel'])
  })

  it('takes whatever two members a non-ensemble model returned', () => {
    const r = { members: { transfer_anchor: {}, context_kernel: {} } } as unknown as PredictionRun
    expect(memberKeys(r)).toEqual(['transfer_anchor', 'context_kernel'])
  })

  it('treats members as a mixture unless the metadata says otherwise', () => {
    expect(membersAreMixture({ metadata: {} } as unknown as PredictionRun)).toBe(true)
    const additive = { metadata: { members_are: 'additive decomposition, not a mixture' } } as unknown as PredictionRun
    expect(membersAreMixture(additive)).toBe(false)
  })
})
