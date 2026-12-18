import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import { startRecording, type Recording } from '../lib/audio'
import { errMsg } from '../lib/format'

export type VoiceLang = 'en-IN' | 'hi-IN'
export type MicState = 'idle' | 'recording' | 'transcribing'

const read = <T extends string>(key: string, ok: readonly T[], fallback: T): T => {
  try { const v = localStorage.getItem(key) as T | null; return v && ok.includes(v) ? v : fallback } catch { return fallback }
}
const write = (key: string, v: string) => { try { localStorage.setItem(key, v) } catch { /* private mode */ } }

/** Microphone (speech to text) and read-aloud (text to speech) for the assistant. The speech service is called by the server. */
export function useVoice() {
  const [lang, setLangState] = useState<VoiceLang>(() => read('vc-voice-lang', ['en-IN', 'hi-IN'] as const, 'en-IN'))
  const [autoSpeak, setAutoState] = useState(() => read('vc-voice-speak', ['on', 'off'] as const, 'off') === 'on')
  const [mic, setMic] = useState<MicState>('idle')
  const [seconds, setSeconds] = useState(0)
  const [playingId, setPlayingId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const rec = useRef<Recording | null>(null)
  const audio = useRef<HTMLAudioElement | null>(null)
  const objectUrl = useRef<string | null>(null)
  const token = useRef(0)                 // a newer request discards an older one still in flight
  const langRef = useRef(lang); langRef.current = lang

  const stopAudio = useCallback(() => {
    token.current++
    audio.current?.pause(); audio.current = null
    if (objectUrl.current) { URL.revokeObjectURL(objectUrl.current); objectUrl.current = null }
    setPlayingId(null)
  }, [])

  const speak = useCallback(async (id: string, text: string) => {
    stopAudio()
    const mine = ++token.current
    setPlayingId(id); setError(null)
    try {
      const blob = await api.tts(text, langRef.current)
      if (mine !== token.current) return
      const url = URL.createObjectURL(blob)
      objectUrl.current = url
      const el = new Audio(url)
      audio.current = el
      el.onended = () => { if (mine === token.current) stopAudio() }
      await el.play()
    } catch (e) {
      if (mine === token.current) { setError(e instanceof DOMException && e.name === 'NotAllowedError' ? 'Your browser blocked autoplay. Press Listen on the reply.' : errMsg(e)); stopAudio() }
    }
  }, [stopAudio])

  const finish = useCallback(async (onText: (t: string) => void) => {
    const r = rec.current
    if (!r) return
    rec.current = null
    setMic('transcribing')
    try {
      const { text } = await api.stt(await r.stop(), langRef.current)
      if (text) onText(text); else setError('I did not catch that. Please try again, closer to the microphone.')
    } catch (e) { setError(errMsg(e)) }
    finally { setMic('idle'); setSeconds(0) }
  }, [])

  const toggleMic = useCallback(async (onText: (t: string) => void) => {
    if (mic === 'transcribing') return
    if (mic === 'recording') { await finish(onText); return }
    stopAudio(); setError(null)                      // never record the assistant's own voice
    try {
      rec.current = await startRecording(() => { void finish(onText) })
      setMic('recording'); setSeconds(0)
    } catch (e) {
      setError(e instanceof DOMException && e.name === 'NotAllowedError' ? 'Microphone permission was denied.' : errMsg(e))
    }
  }, [mic, finish, stopAudio])

  useEffect(() => {
    if (mic !== 'recording') return
    const id = window.setInterval(() => setSeconds(s => s + 1), 1000)
    return () => window.clearInterval(id)
  }, [mic])
  useEffect(() => () => { rec.current?.cancel(); stopAudio() }, [stopAudio])

  return {
    lang, setLang: (l: VoiceLang) => { setLangState(l); write('vc-voice-lang', l) },
    autoSpeak, setAutoSpeak: (v: boolean) => { setAutoState(v); write('vc-voice-speak', v ? 'on' : 'off'); if (!v) stopAudio() },
    mic, seconds, playingId, error, clearError: () => setError(null), toggleMic, speak, stopAudio,
  }
}
