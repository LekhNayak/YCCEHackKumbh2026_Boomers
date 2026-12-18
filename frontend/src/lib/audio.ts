// Browser audio for the assistant: record, then convert to the 16 kHz mono WAV the speech service accepts.

export const MAX_RECORD_MS = 28_000   // the service takes up to 30 s

/** 16-bit PCM WAV from mono samples in [-1, 1]. Pure, so it is unit-tested. */
export function encodeWav(samples: Float32Array, rate = 16000): Blob {
  const buf = new ArrayBuffer(44 + samples.length * 2)
  const v = new DataView(buf)
  const text = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  text(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE'); text(12, 'fmt ')
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  text(36, 'data'); v.setUint32(40, samples.length * 2, true)
  samples.forEach((x, i) => { const s = Math.max(-1, Math.min(1, x)); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true) })
  return new Blob([buf], { type: 'audio/wav' })
}

export async function toWav16k(recording: Blob): Promise<Blob> {
  const ctx = new AudioContext()
  try {
    const decoded = await ctx.decodeAudioData(await recording.arrayBuffer())
    const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * 16000)), 16000)
    const src = off.createBufferSource()
    src.buffer = decoded; src.connect(off.destination); src.start()
    return encodeWav((await off.startRendering()).getChannelData(0))
  } finally { void ctx.close() }
}

export interface Recording { stop: () => Promise<Blob>; cancel: () => void }

/** Starts the microphone. stop() resolves with a WAV; it is also called for you after MAX_RECORD_MS. */
export async function startRecording(onAutoStop?: () => void): Promise<Recording> {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') throw new Error('This browser cannot record audio.')
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } })
  const rec = new MediaRecorder(stream)
  const chunks: Blob[] = []
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data) }
  const release = () => stream.getTracks().forEach(t => t.stop())
  const done = new Promise<Blob>((resolve, reject) => {
    rec.onstop = () => { release(); chunks.length ? toWav16k(new Blob(chunks, { type: rec.mimeType })).then(resolve, reject) : reject(new Error('No audio was recorded.')) }
    rec.onerror = () => { release(); reject(new Error('Recording failed.')) }
  })
  rec.start()
  const timer = window.setTimeout(() => { if (rec.state !== 'inactive') { rec.stop(); onAutoStop?.() } }, MAX_RECORD_MS)
  return {
    stop: () => { window.clearTimeout(timer); if (rec.state !== 'inactive') rec.stop(); return done },
    cancel: () => { window.clearTimeout(timer); rec.onstop = null; if (rec.state !== 'inactive') rec.stop(); release() },
  }
}
