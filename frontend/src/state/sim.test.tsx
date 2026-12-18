import { describe, expect, it, beforeEach, afterEach, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { api } from '../api/client'
import type { RoundDetail, ScoreRow, SimState } from '../api/types'
import { SimProvider, TRACE, useSim } from './sim'

vi.mock('../api/client', () => ({
  api: { simState: vi.fn(), initialize: vi.fn(), step: vi.fn(), round: vi.fn(), reset: vi.fn() },
}))

const TRACE_MS = TRACE.reduce((sum, t) => sum + t.ms, 0)
const row: ScoreRow = { pds: null, mae: null, des_surrogate: null, delta_pearson_degs: null }
const idleState: SimState = { status: { mode: 'idle', round: 0, complete: false }, busy: null, error: null }
const liveState = (round: number): SimState => ({
  status: { mode: 'live', dataset: 'K562', round, complete: false },
  fixed: { initial: 10, batch: 5, rounds: 10 }, busy: null, error: null,
})
const roundOne: RoundDetail = {
  round: 1, policy: 'random', batch: [], labelled: 15, newly_labelled: 5, diagnostics: {}, oracle: null,
  scores: { before: row, after: row, random_before: row, random_after: row, selected_minus_random: row, n_random_arms: 0 },
}

function Probe() {
  const sim = useSim()
  return (
    <div>
      <span data-testid="mode">{sim.mode}</span>
      <span data-testid="shown">{sim.shown}</span>
      <span data-testid="stage">{sim.stage}</span>
      <span data-testid="error">{sim.error ?? ''}</span>
      <button onClick={() => void sim.initialize({ dataset: 'K562' })}>initialize</button>
      <button onClick={() => void sim.next()}>next</button>
    </div>
  )
}

const text = (id: string) => screen.getByTestId(id).textContent
const clickButton = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
/** Let pending promises and fake timers run; React updates are wrapped in act. */
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
const flush = () => act(async () => {})

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(api.simState).mockResolvedValue(idleState)
  vi.mocked(api.round).mockResolvedValue(roundOne)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('SimProvider', () => {
  it('starts idle with nothing shown after the mount check', async () => {
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    expect(api.simState).toHaveBeenCalledTimes(1)
    expect(text('mode')).toBe('idle')
    expect(text('shown')).toBe('0')
    expect(text('stage')).toBe('idle')
  })

  it('initialize sends the config and adopts the returned live state with nothing shown yet', async () => {
    vi.mocked(api.initialize).mockResolvedValue(liveState(0))
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    clickButton('initialize')
    await flush()
    expect(api.initialize).toHaveBeenCalledWith({ dataset: 'K562' })
    expect(text('mode')).toBe('live')
    expect(text('shown')).toBe('0')
  })

  it('next in live mode steps the backend once, refreshes, and reveals round 1 after the trace plays', async () => {
    vi.useFakeTimers()
    vi.mocked(api.initialize).mockResolvedValue(liveState(0))
    vi.mocked(api.step).mockResolvedValue({ event: { round: 1, complete: false, latest_pds: {} } })
    vi.mocked(api.simState).mockResolvedValueOnce(idleState).mockResolvedValueOnce(liveState(1))
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    clickButton('initialize')
    await flush()

    clickButton('next')
    await flush()
    expect(text('stage')).toBe('select')

    await advance(TRACE_MS + 100)
    expect(api.step).toHaveBeenCalledTimes(1)
    expect(api.simState).toHaveBeenCalledTimes(2)
    expect(api.round).toHaveBeenCalledWith(1)
    expect(vi.mocked(api.step).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(api.round).mock.invocationCallOrder[0])
    expect(text('shown')).toBe('1')
    expect(text('stage')).toBe('idle')
  })

  it('two rapid next calls never run two backend steps at once', async () => {
    vi.useFakeTimers()
    let finishStep: (v: { event: { round: number; complete: boolean; latest_pds: Record<string, number | null> } }) => void = () => {}
    vi.mocked(api.initialize).mockResolvedValue(liveState(0))
    vi.mocked(api.step).mockImplementation(() => new Promise(resolve => { finishStep = resolve }))
    vi.mocked(api.simState).mockResolvedValueOnce(idleState).mockResolvedValue(liveState(1))
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    clickButton('initialize')
    await flush()

    clickButton('next')
    clickButton('next')
    await flush()
    expect(api.step).toHaveBeenCalledTimes(1)

    await act(async () => { finishStep({ event: { round: 1, complete: false, latest_pds: {} } }) })
    await advance(TRACE_MS + 100)
    expect(api.step).toHaveBeenCalledTimes(1)
    expect(text('shown')).toBe('1')
  })

  it('a failed step sets the error, keeps shown unchanged and returns the stage to idle', async () => {
    vi.mocked(api.initialize).mockResolvedValue(liveState(0))
    vi.mocked(api.step).mockRejectedValue(new Error('backend fell over'))
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    clickButton('initialize')
    await flush()

    clickButton('next')
    await flush()
    expect(text('error')).toBe('backend fell over')
    expect(text('shown')).toBe('0')
    expect(text('stage')).toBe('idle')
    expect(api.round).not.toHaveBeenCalled()
  })

  it('waits out a server busy simulation.* operation before adopting the state', async () => {
    vi.useFakeTimers()
    vi.mocked(api.simState)
      .mockResolvedValueOnce({ ...liveState(0), busy: { op: 'simulation.step', since: 0 } })
      .mockResolvedValue(liveState(0))
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    expect(text('mode')).toBe('idle')

    await advance(1200)
    expect(api.simState).toHaveBeenCalledTimes(2)
    expect(text('mode')).toBe('live')
  })

  it('does not delay adoption for a busy operation outside simulation.*', async () => {
    vi.mocked(api.simState).mockResolvedValueOnce({ ...liveState(0), busy: { op: 'prediction.run', since: 0 } })
    render(<SimProvider><Probe /></SimProvider>)
    await flush()
    expect(api.simState).toHaveBeenCalledTimes(1)
    expect(text('mode')).toBe('live')
  })
})
