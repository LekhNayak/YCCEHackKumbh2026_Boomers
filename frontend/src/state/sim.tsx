import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from '../api/client'
import type { RoundDetail, SimConfig, SimState } from '../api/types'
import { errMsg, prefersReducedMotion } from '../lib/format'

/** What the pipeline is showing for the round in flight.
 *  computing: the backend is really working (live only, one opaque call per round).
 *  select/oracle/update/evaluate: playback of the completed, recorded trace. */
export type TraceStage = 'idle' | 'computing' | 'select' | 'oracle' | 'update' | 'evaluate'
export const TRACE: { stage: Exclude<TraceStage, 'idle' | 'computing'>; ms: number }[] = [
  { stage: 'select', ms: 2600 }, { stage: 'oracle', ms: 2000 }, { stage: 'update', ms: 1300 }, { stage: 'evaluate', ms: 1400 },
]
export const SPEEDS = [0.5, 1, 2, 4] as const

interface SimCtx {
  state: SimState | null
  /** Rounds revealed to the UI. Live: rounds whose trace has finished playing. Replay: the viewer's cursor. */
  shown: number
  mode: 'idle' | 'live' | 'replay'
  total: number
  stage: TraceStage
  traceRound: number              // round currently animating (0 = none)
  playing: boolean
  speed: number
  setSpeed: (s: number) => void
  working: string | null          // initialize / replay / reset / export label while a request is in flight
  error: string | null
  clearError: () => void
  selectedRound: number | null
  selectRound: (n: number | null) => void
  details: Record<number, RoundDetail>
  loadDetail: (n: number) => Promise<RoundDetail | null>
  initialize: (cfg: Partial<SimConfig>) => Promise<void>
  play: () => void
  pause: () => void
  next: () => Promise<void>
  reset: () => Promise<void>
  loadReplay: (id: string, verify?: boolean) => Promise<void>
  uploadReplay: (f: File, verify?: boolean) => Promise<void>
  exportResults: () => Promise<void>
  /** Jump a replay (or a finished live run) straight to its last round. */
  revealAll: () => void
}
const Ctx = createContext<SimCtx | null>(null)
export const useSim = () => { const c = useContext(Ctx); if (!c) throw new Error('SimProvider missing'); return c }

const sleep = (ms: number) => new Promise<void>(r => setTimeout(r, ms))

export function SimProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<SimState | null>(null)
  const [shown, setShown] = useState(0)
  const [stage, setStage] = useState<TraceStage>('idle')
  const [traceRound, setTraceRound] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [working, setWorking] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selectedRound, setSelectedRound] = useState<number | null>(null)
  const [details, setDetails] = useState<Record<number, RoundDetail>>({})

  const playingRef = useRef(false)
  const busyRef = useRef(false)       // one round at a time, whatever the buttons do
  const speedRef = useRef(1)
  const stateRef = useRef<SimState | null>(null)
  const shownRef = useRef(0)
  speedRef.current = speed
  stateRef.current = state
  shownRef.current = shown

  const mode = state?.status.mode ?? 'idle'
  const total = state?.fixed?.rounds ?? 10

  const apply = useCallback((s: SimState, showAll: boolean) => {
    setState(s); stateRef.current = s
    if (s.status.mode === 'idle') { setShown(0); shownRef.current = 0 }
    else if (showAll) { setShown(s.status.round); shownRef.current = s.status.round }
  }, [])

  const refresh = useCallback(async (showAll = false) => {
    const s = await api.simState()
    apply(s, showAll)
    return s
  }, [apply])

  // Refresh recovery: rejoin whatever the server is doing for this browser.
  useEffect(() => {
    let alive = true
    ;(async () => {
      try {
        let s = await api.simState()
        while (alive && s.busy?.op.startsWith('simulation.')) { setWorking(`Server is running ${s.busy.op.replace('simulation.', '')}…`); await sleep(1200); s = await api.simState() }
        if (!alive) return
        setWorking(null)
        apply(s, true)
        if (s.error) setError(s.error.message)
      } catch (e) { if (alive) setError(errMsg(e)) }
    })()
    return () => { alive = false }
  }, [apply])

  const loadDetail = useCallback(async (n: number) => {
    if (details[n]) return details[n]
    try {
      const d = await api.round(n)
      setDetails(p => ({ ...p, [n]: d }))
      return d
    } catch (e) { setError(errMsg(e)); return null }
  }, [details])

  const playTrace = useCallback(async (n: number) => {
    setTraceRound(n)
    const scale = prefersReducedMotion() ? 0.15 : 1
    for (const { stage: st, ms } of TRACE) {
      setStage(st)
      await sleep((ms * scale) / speedRef.current)
    }
    setShown(n); shownRef.current = n
    setStage('idle'); setTraceRound(0)
  }, [])

  /** One round: live asks the backend; replay just reveals the next stored round. */
  const advance = useCallback(async () => {
    const s = stateRef.current
    if (!s || busyRef.current || s.status.mode === 'idle') return false
    const n = shownRef.current + 1
    if (n > total) return false
    busyRef.current = true
    try {
      if (s.status.mode === 'live') {
        if (s.status.round < n) {
          setStage('computing'); setTraceRound(n)
          await api.step()
          await refresh(false)
        }
      } else if (s.status.round < n) { return false }
      await loadDetail(n)
      setSelectedRound(n)
      await playTrace(n)
      return true
    } catch (e) {
      setError(errMsg(e)); setStage('idle'); setTraceRound(0)
      return false
    } finally { busyRef.current = false }
  }, [loadDetail, playTrace, refresh, total])

  const play = useCallback(() => {
    if (playingRef.current) return
    playingRef.current = true; setPlaying(true)
    ;(async () => {
      while (playingRef.current) {
        const moved = await advance()
        if (!moved || shownRef.current >= total) break
        await sleep(350 / speedRef.current)
      }
      playingRef.current = false; setPlaying(false)
    })()
  }, [advance, total])

  const pause = useCallback(() => { playingRef.current = false; setPlaying(false) }, [])
  const next = useCallback(async () => { pause(); await advance() }, [advance, pause])

  const guarded = useCallback(async (label: string, fn: () => Promise<SimState | void>, showAll = true) => {
    pause(); setWorking(label); setError(null)
    try {
      const s = await fn()
      if (s) { apply(s, showAll); setDetails({}); setSelectedRound(null) }
    } catch (e) { setError(errMsg(e)) }
    finally { setWorking(null) }
  }, [apply, pause])

  const initialize = useCallback((cfg: Partial<SimConfig>) => guarded('Fitting the learner on 300 labelled targets…',
    () => api.initialize(cfg)), [guarded])
  const reset = useCallback(() => guarded('Resetting…', () => api.reset()), [guarded])
  const loadReplay = useCallback((id: string, verify = false) => guarded('Validating replay…', () => api.loadReplay(id, verify), false), [guarded])
  const uploadReplay = useCallback((f: File, verify = false) => guarded('Validating uploaded replay…', () => api.uploadReplay(f, verify), false), [guarded])
  const exportResults = useCallback(async () => {
    setError(null)
    try { await api.exportResults() } catch (e) { setError(errMsg(e)) }
  }, [])

  const revealAll = useCallback(() => {
    pause()
    const r = stateRef.current?.status.round ?? 0
    setShown(r); shownRef.current = r
    if (r) { loadDetail(r); setSelectedRound(r) }
  }, [loadDetail, pause])

  const value = useMemo<SimCtx>(() => ({
    state, shown, mode, total, stage, traceRound, playing, speed, setSpeed, working, error,
    clearError: () => setError(null), selectedRound, selectRound: setSelectedRound, details, loadDetail,
    initialize, play, pause, next, reset, loadReplay, uploadReplay, exportResults, revealAll,
  }), [state, shown, mode, total, stage, traceRound, playing, speed, working, error, selectedRound, details,
    loadDetail, initialize, play, pause, next, reset, loadReplay, uploadReplay, exportResults, revealAll])
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
