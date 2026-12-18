import { useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { SimState, SimUncertainty } from '../../api/types'
import { errMsg } from '../../lib/format'

const RETRY_AFTER_MS = 1500
const RESUME_AFTER_MS = 4000
const MAX_RESUMES = 5

export interface ArmBlocks {
  rounds: Record<number, SimUncertainty>
  error: string | null
  busy: boolean
  loading: boolean
  retry: () => void
}

interface Store { done: Map<string, SimUncertainty>; pending: Map<string, Promise<SimUncertainty>> }

const sleep = (ms: number) => new Promise<void>(r => setTimeout(r, ms))
const runKey = (s: SimState) => JSON.stringify([s.fingerprint ?? null, s.replay_source ?? null, s.config ?? null])

async function fetchBlock(arm: string, round: number): Promise<SimUncertainty> {
  try {
    return await api.simUncertainty(arm, round)
  } catch (e) {
    if (!(e instanceof ApiError && e.busy)) throw e
    await sleep(RETRY_AFTER_MS)
    return api.simUncertainty(arm, round)
  }
}

/** One request per arm:round per run, even when the loop restarts or two readers ask at once. */
function getBlock(store: Store, arm: string, round: number): Promise<SimUncertainty> {
  const key = `${arm}:${round}`
  const hit = store.done.get(key)
  if (hit) return Promise.resolve(hit)
  const running = store.pending.get(key)
  if (running) return running
  const p = fetchBlock(arm, round).then(
    d => { store.done.set(key, d); store.pending.delete(key); return d },
    (e: unknown) => { store.pending.delete(key); throw e },
  )
  store.pending.set(key, p)
  return p
}

/** Fetches arm:round for the chosen round first, then every round 0..shown in order (cached per run). */
export function useArmBlocks(state: SimState, arm: string, round: number, shown: number): ArmBlocks {
  const key = runKey(state)
  const store = useMemo<Store>(() => ({ done: new Map(), pending: new Map() }), [key])
  const [tick, setTick] = useState(0)
  const resumes = useRef(0)
  const [out, setOut] = useState<Omit<ArmBlocks, 'retry'>>({ rounds: {}, error: null, busy: false, loading: true })

  useEffect(() => {
    let alive = true
    const rounds: Record<number, SimUncertainty> = {}
    for (let r = 0; r <= shown; r++) {
      const hit = store.done.get(`${arm}:${r}`)
      if (hit) rounds[r] = hit
    }
    const order = [round, ...Array.from({ length: shown + 1 }, (_, i) => i).filter(i => i !== round)]
    setOut({ rounds: { ...rounds }, error: null, busy: false, loading: true })
    void (async () => {
      for (const r of order) {
        try {
          rounds[r] = await getBlock(store, arm, r)
        } catch (e) {
          if (!alive) return
          const busy = e instanceof ApiError && e.busy
          setOut({ rounds: { ...rounds }, error: busy ? null : errMsg(e), busy, loading: false })
          return
        }
        if (!alive) return
        setOut(p => ({ ...p, rounds: { ...rounds } }))
      }
      if (alive) setOut(p => ({ ...p, loading: false }))
    })()
    return () => { alive = false }
  }, [store, arm, round, shown, tick])

  // Busy backend: resume a few times, spaced apart, then leave a Retry button.
  useEffect(() => {
    const timer = out.busy && resumes.current < MAX_RESUMES
      ? window.setTimeout(() => { resumes.current += 1; setTick(t => t + 1) }, RESUME_AFTER_MS)
      : undefined
    return () => window.clearTimeout(timer)
  }, [out.busy, tick])

  return {
    ...out,
    retry: () => { resumes.current = 0; setTick(t => t + 1) },
  }
}
