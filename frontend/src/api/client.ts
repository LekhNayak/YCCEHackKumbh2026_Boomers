import type {
  AppConfig, BenchmarkSource, PredictionRun, PredictionState, DevTarget, ReplayEntry, RoundDetail,
  SimState, SimUncertainty, Stage1Evaluation, Stage1Uncertainty, SimConfig, ModelMetadata,
} from './types'

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public extra: Record<string, unknown> = {}) {
    super(message)
  }
  get busy() { return this.code === 'busy' }
  get unavailable() { return this.code === 'unavailable' }
}

// One id per browser: lets a refreshed page rejoin the same server-side run.
function sessionId(): string {
  try {
    let id = localStorage.getItem('vc-session')
    if (!id) { id = crypto.randomUUID().replace(/-/g, ''); localStorage.setItem('vc-session', id) }
    return id
  } catch { return (window as unknown as { __vc?: string }).__vc ??= crypto.randomUUID().replace(/-/g, '') }
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  headers.set('X-Session', sessionId())
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  let res: Response
  try { res = await fetch(`/api${path}`, { ...init, headers }) }
  catch { throw new ApiError(0, 'offline', 'Cannot reach the backend. Start it with: python -m uvicorn backend.app:app --port 8000') }
  if (!res.ok) {
    let detail: unknown = {}
    try { detail = (await res.json()).detail ?? {} } catch { /* non-JSON error body */ }
    const d = (typeof detail === 'object' && detail !== null ? detail : { message: String(detail) }) as { code?: string; message?: string; [k: string]: unknown }
    const { code = 'error', message = `Request failed (${res.status})`, ...extra } = d
    throw new ApiError(res.status, code, message, extra)
  }
  return res.json() as Promise<T>
}

/** The backend runs one job per session; a read-like call that meets a busy answer waits and retries. */
async function retryBusy<T>(fn: () => Promise<T>, tries = 4): Promise<T> {
  for (let i = 1; ; i++) {
    try { return await fn() }
    catch (e) {
      if (!(e instanceof ApiError && e.busy) || i >= tries) throw e
      await new Promise(r => setTimeout(r, 1200))
    }
  }
}

const post = <T,>(p: string, body?: unknown) => call<T>(p, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) })

export const api = {
  health: () => call<{ ok: boolean; data_files: Record<string, boolean>; checkpoints: Record<string, boolean> }>('/health'),
  config: () => call<AppConfig>('/config'),
  benchmarks: () => call<{ sources: BenchmarkSource[] }>('/benchmarks'),

  predictionState: () => call<PredictionState>('/prediction/state'),
  loadModel: (line: string, name: string) => post<{ loaded: true; line: string; name: string; metadata: ModelMetadata }>('/prediction/load', { line, name }),
  targets: () => call<{ line: string; targets: DevTarget[] }>('/prediction/targets'),
  predict: (index: number, limit = 100) => retryBusy(() => post<PredictionRun>('/prediction/run', { index, limit })),
  uncertainty: (index: number) => retryBusy(() => post<Stage1Uncertainty>('/prediction/uncertainty', { index })),
  evaluate: () => post<Stage1Evaluation>('/prediction/evaluate'),
  evaluations: () => call<{ evaluations: Stage1Evaluation[] }>('/prediction/evaluations'),

  simState: () => call<SimState>('/simulation/state'),
  initialize: (cfg: Partial<SimConfig>) => post<SimState>('/simulation/initialize', cfg),
  step: () => post<{ event: { round: number; complete: boolean; latest_pds: Record<string, number | null> } }>('/simulation/step'),
  reset: () => post<SimState>('/simulation/reset'),
  round: (n: number) => call<RoundDetail>(`/simulation/round/${n}`),
  simUncertainty: (arm: string, round: number) => call<SimUncertainty>(`/simulation/uncertainty?arm=${encodeURIComponent(arm)}&round=${round}`),
  replays: () => call<{ replays: ReplayEntry[] }>('/simulation/replays'),
  loadReplay: (id: string, verify = false) => post<SimState>('/simulation/replay', { id, verify_dataset: verify }),
  uploadReplay: (file: File, verify = false) => {
    const fd = new FormData(); fd.append('file', file)
    return call<SimState>(`/simulation/replay/upload?verify_dataset=${verify}`, { method: 'POST', body: fd })
  },
  chat: (messages: { role: 'user' | 'assistant'; content: string }[], page: string, language = 'en-IN') =>
    post<{ reply: string; flag: { category: string } | null }>('/chat', { messages, page, language }),
  stt: (wav: Blob, language: string) => {
    const fd = new FormData(); fd.append('file', wav, 'question.wav')
    return call<{ text: string }>(`/chat/stt?language=${encodeURIComponent(language)}`, { method: 'POST', body: fd })
  },
  /** One sentence batch of a reply as audio, plus how many batches the reply has in all. */
  tts: async (text: string, language: string, part = 0) => {
    const res = await fetch('/api/chat/tts', { method: 'POST', headers: { 'X-Session': sessionId(), 'Content-Type': 'application/json' }, body: JSON.stringify({ text, language, part }) })
    if (!res.ok) { const d = (await res.json().catch(() => ({}))).detail ?? {}; throw new ApiError(res.status, d.code ?? 'error', d.message ?? 'Could not read the reply aloud') }
    return { blob: await res.blob(), parts: Number(res.headers.get('X-Parts')) || 1 }
  },
  exportResults: async () => {
    const res = await fetch('/api/simulation/export', { method: 'POST', headers: { 'X-Session': sessionId() } })
    if (!res.ok) { const d = (await res.json().catch(() => ({}))).detail ?? {}; throw new ApiError(res.status, d.code ?? 'error', d.message ?? 'Export failed') }
    const name = /filename="?([^";]+)"?/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? 'simulation.json'
    const url = URL.createObjectURL(await res.blob())
    const a = Object.assign(document.createElement('a'), { href: url, download: name })
    a.click(); URL.revokeObjectURL(url)
    return name
  },
}
