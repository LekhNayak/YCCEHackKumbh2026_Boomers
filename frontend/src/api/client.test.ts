import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, api } from './client'

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

let fetchMock: ReturnType<typeof vi.fn>

beforeEach(() => {
  localStorage.clear()
  fetchMock = vi.fn()
  vi.stubGlobal('fetch', fetchMock)
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('session header', () => {
  it('sends the same X-Session on every call and persists it in localStorage', async () => {
    fetchMock.mockImplementation(async () => jsonResponse(200, { ok: true, data_files: {}, checkpoints: {} }))
    await api.health()
    await api.config()

    const first = new Headers(fetchMock.mock.calls[0][1].headers).get('X-Session')
    const second = new Headers(fetchMock.mock.calls[1][1].headers).get('X-Session')
    expect(first).toBeTruthy()
    expect(second).toBe(first)
    expect(localStorage.getItem('vc-session')).toBe(first)
  })
})

describe('error mapping', () => {
  it('turns a 409 busy detail into an ApiError with busy true and the extra fields', async () => {
    fetchMock.mockResolvedValue(jsonResponse(409, { detail: { code: 'busy', message: 'x', op: 'simulation.step' } }))
    const err = await api.step().catch((e: unknown) => e)
    expect(err).toBeInstanceOf(ApiError)
    const e = err as ApiError
    expect(e.status).toBe(409)
    expect(e.busy).toBe(true)
    expect(e.unavailable).toBe(false)
    expect(e.message).toBe('x')
    expect(e.extra.op).toBe('simulation.step')
  })

  it('marks an unavailable code as unavailable', async () => {
    fetchMock.mockResolvedValue(jsonResponse(503, { detail: { code: 'unavailable', message: 'no data' } }))
    const err = (await api.evaluate().catch((e: unknown) => e)) as ApiError
    expect(err.unavailable).toBe(true)
    expect(err.busy).toBe(false)
    expect(err.message).toBe('no data')
  })

  it('reports a network failure as status 0 code offline, pointing at the backend start command', async () => {
    fetchMock.mockRejectedValue(new TypeError('Failed to fetch'))
    const err = (await api.config().catch((e: unknown) => e)) as ApiError
    expect(err).toBeInstanceOf(ApiError)
    expect(err.status).toBe(0)
    expect(err.code).toBe('offline')
    expect(err.message).toMatch(/backend/)
    expect(err.message).toMatch(/uvicorn/)
  })

  it('falls back to a generic message with the status when the error body is not JSON', async () => {
    fetchMock.mockResolvedValue(new Response('<html>Bad Gateway</html>', { status: 502 }))
    const err = (await api.config().catch((e: unknown) => e)) as ApiError
    expect(err.status).toBe(502)
    expect(err.code).toBe('error')
    expect(err.message).toBe('Request failed (502)')
  })
})

describe('requests', () => {
  it('POSTs predict as JSON to the prediction run route', async () => {
    fetchMock.mockResolvedValue(jsonResponse(200, {}))
    await api.predict(3, 50)

    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/prediction/run')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({ index: 3, limit: 50 })
    expect(new Headers(init.headers).get('Content-Type')).toBe('application/json')
  })

  it('sends a replay upload as FormData without a manual Content-Type', async () => {
    fetchMock.mockResolvedValue(jsonResponse(200, {}))
    const file = new File(['{}'], 'run.json', { type: 'application/json' })
    await api.uploadReplay(file)

    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/simulation/replay/upload?verify_dataset=false')
    expect(init.body).toBeInstanceOf(FormData)
    expect((init.body as FormData).get('file')).toBeInstanceOf(File)
    expect(new Headers(init.headers).has('Content-Type')).toBe(false)
  })

  it('keeps a plain string detail as the message', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail: 'Not Found' }), { status: 404 })))
    await expect(api.config()).rejects.toMatchObject({ status: 404, message: 'Not Found', extra: {} })
  })
})
