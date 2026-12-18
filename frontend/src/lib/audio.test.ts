import { encodeWav } from './audio'

// jsdom's Blob has no arrayBuffer(); FileReader is what it does implement
const bytes = (b: Blob) => new Promise<DataView>((resolve, reject) => {
  const fr = new FileReader()
  fr.onload = () => resolve(new DataView(fr.result as ArrayBuffer)); fr.onerror = () => reject(fr.error)
  fr.readAsArrayBuffer(b)
})
const tag = (v: DataView, o: number) => String.fromCharCode(...[0, 1, 2, 3].map(i => v.getUint8(o + i)))

describe('encodeWav', () => {
  it('writes a valid 16 kHz mono 16-bit header and data length', async () => {
    const v = await bytes(encodeWav(new Float32Array(160)))
    expect([tag(v, 0), tag(v, 8), tag(v, 12), tag(v, 36)]).toEqual(['RIFF', 'WAVE', 'fmt ', 'data'])
    expect(v.getUint16(20, true)).toBe(1)        // PCM
    expect(v.getUint16(22, true)).toBe(1)        // mono
    expect(v.getUint32(24, true)).toBe(16000)    // sample rate
    expect(v.getUint16(34, true)).toBe(16)       // bits per sample
    expect(v.getUint32(40, true)).toBe(320)      // 160 samples * 2 bytes
    expect(v.byteLength).toBe(44 + 320)
  })

  it('clips out-of-range samples instead of wrapping', async () => {
    const v = await bytes(encodeWav(new Float32Array([2, -2, 0.5])))
    expect(v.getInt16(44, true)).toBe(32767)
    expect(v.getInt16(46, true)).toBe(-32768)
    expect(v.getInt16(48, true)).toBe(Math.trunc(0.5 * 0x7fff))
  })
})
