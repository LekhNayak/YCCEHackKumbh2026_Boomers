import { Fragment, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import { Flag, Loader2, Mic, MessageSquare, Send, Square, Volume2, VolumeX, X } from 'lucide-react'
import { api } from '../api/client'
import { errMsg } from '../lib/format'
import { useApp } from '../state/app'
import { useSim } from '../state/sim'
import { ModeBadge } from '../components/ui'
import { useVoice } from './useVoice'

export interface ChatMessage { id: string; role: 'user' | 'assistant' | 'system'; text: string; flag?: string }

const FLAG_LABEL: Record<string, string> = {
  off_topic: 'off-topic', abuse: 'abusive', medical_advice: 'medical advice', fabrication: 'invented results',
  prompt_injection: 'instruction override', secret_request: 'secret request',
}

/** The model call happens on the server, which also holds the run context. The browser sends only the conversation. */
export async function sendChatMessage(history: ChatMessage[], page: string, language = 'en-IN') {
  const turns = history.filter((m): m is ChatMessage & { role: 'user' | 'assistant' } => m.role !== 'system')
    .map(m => ({ role: m.role, content: m.text }))
  return api.chat(turns, page, language)
}

// Minimal, safe formatting: **bold**, "- " bullets and line breaks. No HTML is ever injected.
function inline(t: string): ReactNode[] {
  return t.split(/(\*\*[^*]+\*\*)/g).map((p, i) => p.startsWith('**') && p.endsWith('**') ? <b key={i}>{p.slice(2, -2)}</b> : <Fragment key={i}>{p}</Fragment>)
}
function Rich({ text }: { text: string }) {
  const out: ReactNode[] = []
  let bullets: string[] = []
  const flush = () => { if (bullets.length) { out.push(<ul key={out.length}>{bullets.map((b, i) => <li key={i}>{inline(b)}</li>)}</ul>); bullets = [] } }
  for (const line of text.split('\n')) {
    const m = /^\s*[-*•]\s+(.*)$/.exec(line)
    if (m) bullets.push(m[1])
    else { flush(); if (line.trim()) out.push(<p key={out.length}>{inline(line)}</p>) }
  }
  flush()
  return <>{out}</>
}

export function ChatPanel() {
  const { setChatOpen, line } = useApp()
  const { mode, state } = useSim()
  const { pathname } = useLocation()
  const [messages, setMessages] = useState<ChatMessage[]>([
    { id: 'hello', role: 'system', text: 'Ask about the current run, the datasets or the project.' },
  ])
  const [text, setText] = useState('')
  const [pending, setPending] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  const voice = useVoice()
  const live = useRef(voice); live.current = voice      // read after awaits: the toggles may have changed meanwhile
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [messages, pending])

  const hasRun = mode !== 'idle'
  const starters = hasRun
    ? ['Explain this run in simple words', 'Why did it pick these targets?', 'Did the policy beat Random?', 'What does the uncertainty mean?']
    : ['What are K562 and RPE1?', 'What does this project do?', 'How do I start a run?']

  async function send(q: string) {
    q = q.trim()
    if (!q || pending) return
    const mine: ChatMessage = { id: crypto.randomUUID(), role: 'user', text: q }
    const history = [...messages, mine]
    setMessages(history); setText(''); setPending(true)
    try {
      const r = await sendChatMessage(history, pathname, live.current.lang)
      const id = crypto.randomUUID()
      setMessages(m => [...m, { id, role: 'assistant', text: r.reply, flag: r.flag?.category }])
      if (live.current.autoSpeak) void live.current.speak(id, r.reply)
    } catch (err) {
      setMessages(m => [...m, { id: crypto.randomUUID(), role: 'system', text: errMsg(err) }])
    } finally { setPending(false) }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); void send(text) }

  return (
    <aside className="chat" aria-label="Assistant">
      <header className="chat-head">
        <MessageSquare size={18} className="muted" /><h2>Assistant</h2>
        <div className="chat-tools">
          <div className="seg chat-lang" role="radiogroup" aria-label="Voice language">
            {(['en-IN', 'hi-IN'] as const).map(l => (
              <label key={l}><input type="radio" name="voice-lang" checked={voice.lang === l} onChange={() => voice.setLang(l)} /><span>{l === 'en-IN' ? 'EN' : 'हिन्दी'}</span></label>
            ))}
          </div>
          <button type="button" className={`btn btn-ghost icon ${voice.autoSpeak ? 'chat-on' : ''}`} onClick={() => voice.setAutoSpeak(!voice.autoSpeak)}
            aria-pressed={voice.autoSpeak} aria-label="Read replies aloud" title={voice.autoSpeak ? 'Replies are read aloud' : 'Read replies aloud'}>
            {voice.autoSpeak ? <Volume2 size={16} /> : <VolumeX size={16} />}
          </button>
        </div>
        <button className="btn btn-ghost icon"
 onClick={() => setChatOpen(false)} aria-label="Close the assistant"><X size={16} /></button>
      </header>
      <div className="chat-context" title="The assistant answers from this run only">
        <span className="label-micro">Context</span><ModeBadge size="sm" />
        <span className="xs muted truncate">{hasRun ? `${state?.config?.dataset ?? line} · round ${state?.status.round ?? 0}/10` : `no run yet · ${line}`}</span>
      </div>
      <div className="chat-log" role="log" aria-live="polite">
        {messages.map(m => m.role === 'system'
          ? <div key={m.id} className="chat-note">{m.text}</div>
          : <div key={m.id} className={`bubble ${m.role}`}>
              <span className="who">{m.role === 'user' ? 'You' : 'Assistant'}</span>
              {m.role === 'assistant' ? <Rich text={m.text} /> : m.text}
              {m.role === 'assistant' && (
                <button type="button" className="chat-listen" onClick={() => voice.playingId === m.id ? voice.stopAudio() : void voice.speak(m.id, m.text)} aria-label={voice.playingId === m.id ? 'Stop reading' : 'Read this reply aloud'}>
                  {voice.playingId === m.id ? <><Square size={11} /> Stop</> : <><Volume2 size={11} /> Listen</>}
                </button>
              )}
              {m.flag && <span className="chat-flag"><Flag size={11} /> Flagged: {FLAG_LABEL[m.flag] ?? m.flag}</span>}
            </div>)}
        {pending && <div className="bubble assistant pulse">Thinking…</div>}
        {messages.length === 1 && !pending && (
          <div className="chat-starters">{starters.map(s => <button key={s} type="button" className="chip outline" onClick={() => void send(s)}>{s}</button>)}</div>
        )}
        <div ref={end} />
      </div>
      {voice.error && <div className="chat-voice-error" role="alert">{voice.error}<button type="button" onClick={voice.clearError} aria-label="Dismiss">×</button></div>}
      {voice.mic !== 'idle' && (
        <div className="chat-rec" role="status" aria-live="polite">
          {voice.mic === 'recording' ? <><span className="chat-rec__dot" />Listening… tap the mic to send <span className="tnum">0:{String(voice.seconds).padStart(2, '0')}</span></> : <><Loader2 size={13} className="spin" />Understanding what you said…</>}
        </div>
      )}
      <form className="chat-input" onSubmit={submit}>
        <button type="button" className={`btn icon chat-mic ${voice.mic === 'recording' ? 'on' : 'btn-outline'}`} style={{ width: 40, height: 40, borderRadius: 9999 }}
          onClick={() => void voice.toggleMic(t => void send(t))} disabled={pending || voice.mic === 'transcribing'}
          aria-label={voice.mic === 'recording' ? 'Stop recording and send' : 'Ask by voice'} aria-pressed={voice.mic === 'recording'}>
          {voice.mic === 'recording' ? <Square size={14} /> : <Mic size={16} />}
        </button>
        <input value={text} onChange={e => setText(e.target.value)} maxLength={1500} placeholder={voice.lang === 'hi-IN' ? 'इस रन के बारे में पूछें…' : 'Ask about this run…'} aria-label="Message" disabled={pending} />
        <button className="btn btn-primary icon" style={{ width: 40, height: 40, borderRadius: 9999 }} disabled={!text.trim() || pending} aria-label="Send"><Send size={16} /></button>
      </form>
    </aside>
  )
}
