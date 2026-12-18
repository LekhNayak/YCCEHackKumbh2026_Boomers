import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from '../api/client'
import type { AppConfig, CellLine, ModelMetadata, Stage1Evaluation } from '../api/types'
import { errMsg } from '../lib/format'

interface Stage1 {
  loaded: boolean; line?: CellLine; name?: string; metadata?: ModelMetadata
  loading: boolean; error: string | null
}
interface AppCtx {
  config: AppConfig | null
  configError: string | null
  line: CellLine
  setLine: (l: CellLine) => void
  stage1: Stage1
  /** Load a registered model for the active line. Resolves when the checkpoint is ready. */
  /** Resolves true when the model is loaded, false when it failed; the reason lands in `stage1.error`. */
  loadModel: (name: string, line?: CellLine) => Promise<boolean>
  evaluations: Record<string, Stage1Evaluation>
  evaluating: boolean
  evaluate: () => Promise<void>
  chatOpen: boolean
  setChatOpen: (v: boolean) => void
  tourOpen: boolean
  setTourOpen: (v: boolean) => void
}
const Ctx = createContext<AppCtx | null>(null)
export const useApp = () => { const c = useContext(Ctx); if (!c) throw new Error('AppProvider missing'); return c }

const stored = <T extends string>(key: string, ok: readonly T[], fallback: T): T => {
  try { const v = localStorage.getItem(key) as T | null; return v && ok.includes(v) ? v : fallback } catch { return fallback }
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [config, setConfig] = useState<AppConfig | null>(null)
  const [configError, setConfigError] = useState<string | null>(null)
  const [line, setLineState] = useState<CellLine>(() => stored('vc-line', ['K562', 'RPE1'] as const, 'K562'))
  const [stage1, setStage1] = useState<Stage1>({ loaded: false, loading: false, error: null })
  const [evaluations, setEvaluations] = useState<Record<string, Stage1Evaluation>>({})
  const [evaluating, setEvaluating] = useState(false)
  const [chatOpen, setChatOpen] = useState(false)
  const [tourOpen, setTourOpen] = useState(false)
  const loadSeq = useRef(0)

  useEffect(() => {
    api.config().then(setConfig).catch(e => setConfigError(errMsg(e)))
    api.predictionState().then(s => {
      if (s.loaded && s.line) setStage1(p => ({ ...p, loaded: true, line: s.line, name: s.name, metadata: s.metadata }))
    }).catch(() => { /* the config call already reports an unreachable backend */ })
    api.evaluations().then(r => setEvaluations(Object.fromEntries(r.evaluations.map(e => [`${e.cell_line}:${e.model}`, e])))).catch(() => {})
  }, [])

  const setLine = useCallback((l: CellLine) => {
    setLineState(l)
    try { localStorage.setItem('vc-line', l) } catch { /* private mode */ }
  }, [])

  const loadModel = useCallback(async (name: string, target?: CellLine) => {
    const ln = target ?? line
    const seq = ++loadSeq.current
    setStage1(p => ({ ...p, loading: true, error: null }))
    try {
      const r = await api.loadModel(ln, name)
      if (seq === loadSeq.current) setStage1({ loaded: true, line: ln, name, metadata: r.metadata, loading: false, error: null })
      return true
    } catch (e) {
      if (seq === loadSeq.current) setStage1(p => ({ ...p, loaded: false, loading: false, error: errMsg(e) }))
      return false
    }
  }, [line])

  const evaluate = useCallback(async () => {
    setEvaluating(true)
    try {
      const r = await api.evaluate()
      setEvaluations(p => ({ ...p, [`${r.cell_line}:${r.model}`]: r }))
    } finally { setEvaluating(false) }
  }, [])

  const value = useMemo(() => ({
    config, configError, line, setLine, stage1, loadModel, evaluations, evaluating, evaluate,
    chatOpen, setChatOpen, tourOpen, setTourOpen,
  }), [config, configError, line, setLine, stage1, loadModel, evaluations, evaluating, evaluate, chatOpen, tourOpen])
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
