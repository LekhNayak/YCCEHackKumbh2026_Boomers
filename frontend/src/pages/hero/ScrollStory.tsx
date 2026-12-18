import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, ChevronDown, Database, RefreshCw, Target, Activity } from 'lucide-react'
import { Link } from 'react-router-dom'
import './ScrollStory.css'

// An illustration of the loop, driven by scroll position: no cursor, no timers, nothing to desync.
// Shapes only. The curves are schematic, carry no axis numbers and are not results.

const COLS = 14, ROWS = 7, N = COLS * ROWS
const INITIAL = 30, PER_ROUND = 6, ROUNDS = 10
const rankOf = (() => {                       // fixed shuffle so the picture is the same on every visit
  const order = Array.from({ length: N }, (_, i) => i)
  let seed = 7
  for (let i = N - 1; i > 0; i--) { seed = (seed * 1103515245 + 12345) & 0x7fffffff; const j = seed % (i + 1); [order[i], order[j]] = [order[j], order[i]] }
  const rank = new Array<number>(N)
  order.forEach((dot, r) => { rank[dot] = r })
  return rank
})()
const SELECTED = [0, .05, .17, .27, .35, .43, .5, .56, .62, .68, .72]   // schematic, normalised
const RANDOM = [0, .04, .13, .21, .27, .33, .38, .43, .47, .5, .53]

const STEPS = [
  { key: 'select', icon: Target, title: 'The policy picks 20 targets', body: 'Chosen from the unlabelled pool, with a recorded reason for each.' },
  { key: 'oracle', icon: Database, title: 'The Simulated Oracle reveals their labels', body: 'Archived results. No wet-lab experiment is run.' },
  { key: 'update', icon: RefreshCw, title: 'The learner refits', body: 'It now knows 20 more targets than before.' },
  { key: 'score', icon: Activity, title: 'The held-out score is measured again', body: 'The curve moves, and the next round begins.' },
] as const
type Phase = (typeof STEPS)[number]['key']

function useScrollProgress(ref: React.RefObject<HTMLElement>) {
  const [p, setP] = useState(0)
  useEffect(() => {
    let raf = 0
    const read = () => {
      raf = 0
      const el = ref.current
      if (!el) return
      const r = el.getBoundingClientRect()
      const span = r.height - window.innerHeight
      setP(Math.min(1, Math.max(0, span <= 0 ? 0 : -r.top / span)))
    }
    const on = () => { if (!raf) raf = requestAnimationFrame(read) }
    read()
    window.addEventListener('scroll', on, { passive: true }); window.addEventListener('resize', on)
    return () => { window.removeEventListener('scroll', on); window.removeEventListener('resize', on); if (raf) cancelAnimationFrame(raf) }
  }, [ref])
  return p
}

function curvePoints(vals: number[], upto: number, w: number, h: number) {
  const pts: string[] = []
  const last = Math.min(vals.length - 1, upto)
  for (let i = 0; i <= Math.floor(last); i++) pts.push(`${(i / (vals.length - 1)) * w},${h - vals[i] * h}`)
  const f = last - Math.floor(last)
  if (f > 0 && Math.floor(last) + 1 < vals.length) {
    const a = vals[Math.floor(last)], b = vals[Math.floor(last) + 1], v = a + (b - a) * f
    pts.push(`${((Math.floor(last) + f) / (vals.length - 1)) * w},${h - v * h}`)
  }
  return pts.join(' ')
}

export function ScrollStory() {
  const ref = useRef<HTMLElement>(null)
  const p = useScrollProgress(ref)
  const t = p * ROUNDS
  const round = Math.min(ROUNDS - 1, Math.floor(t))
  const frac = p >= 1 ? 1 : t - round
  const phase: Phase = frac < 0.3 ? 'select' : frac < 0.55 ? 'oracle' : frac < 0.8 ? 'update' : 'score'
  const started = p > 0.004
  const done = p >= 0.985
  const learned = round + (frac >= 0.55 ? 1 : 0)                  // rounds whose labels the learner holds
  const scored = round + (frac >= 0.8 ? (frac - 0.8) / 0.2 : 0)   // fractional index drawn on the curve
  const scoredDraw = done ? ROUNDS : scored
  const stepIdx = STEPS.findIndex(s => s.key === phase)

  const dots = useMemo(() => Array.from({ length: N }, (_, i) => rankOf[i]), [])
  const stateOf = (rank: number) => {
    if (rank < INITIAL) return 'initial'
    const k = rank - INITIAL, r = Math.floor(k / PER_ROUND)
    if (r >= ROUNDS) return 'held'
    if (r < learned) return 'acquired'
    if (r === round && !done && started) return 'picked'
    return 'open'
  }

  return (
    <section className="story" ref={ref} aria-label="How a round works, as an illustration">
      <div className="story__sticky">
        <div className="story__text">
          <span className="label-micro">Scroll to run the loop</span>
          <ol className="story__steps">
            {STEPS.map((s, i) => (
              <li key={s.key} className={started && !done && i === stepIdx ? 'on' : ''}>
                <span className="story__ico"><s.icon size={16} /></span>
                <div><b>{s.title}</b><span>{s.body}</span></div>
              </li>
            ))}
          </ol>
          <div className="story__foot">
            {!started && <span className="story__hint"><ChevronDown size={16} />Scroll down</span>}
            {started && !done && <span className="tnum story__round">Round {round + 1} of {ROUNDS}</span>}
            {done && <Link to="/app/lab" className="btn btn-primary hero-cta">Try it in the Lab<ArrowRight size={16} /></Link>}
          </div>
          <span className="story__cap">Illustration, not results</span>
        </div>

        <div className="story-win" aria-hidden="true">
          <div className="story-win__bar"><i /><i /><i /><span>Active Learning Lab</span></div>
          <div className="story-win__body">
            <div className="story-top">
              <span className="chip dark">Round {started ? Math.min(ROUNDS, round + 1) : 0} / {ROUNDS}</span>
              <span className="story-count tnum">{INITIAL * 10 + 20 * learned} labelled</span>
              <div className="story-track">
                {Array.from({ length: ROUNDS }, (_, i) => <i key={i} className={i < Math.floor(scoredDraw) || (done && i < ROUNDS) ? 'on' : ''} />)}
              </div>
            </div>
            <div className="story-main">
              <div className="story-pool">
                <div className="story-dots">
                  {dots.map((rank, i) => <i key={i} data-s={stateOf(rank)} data-phase={phase} />)}
                </div>
                <div className="story-legend">
                  <span><i data-s="initial" />Labelled</span><span><i data-s="open" />Unlabelled</span>
                  <span><i data-s="picked" />Picked</span><span><i data-s="held" />Held-out</span>
                </div>
              </div>
              <div className="story-side">
                <div className={`story-oracle ${phase === 'oracle' && started && !done ? 'on' : ''}`}>
                  <Database size={18} /><b>Simulated Oracle</b><span>archived labels</span>
                </div>
                <div className="story-chart">
                  <svg viewBox="0 0 300 150" preserveAspectRatio="none">
                    {[0.25, 0.5, 0.75].map(y => <line key={y} x1="0" x2="300" y1={150 * y} y2={150 * y} className="story-grid" />)}
                    <polyline points={curvePoints(RANDOM, scoredDraw, 300, 140)} className="story-line random" />
                    <polyline points={curvePoints(SELECTED, scoredDraw, 300, 140)} className="story-line selected" />
                  </svg>
                  <div className="story-key"><span><i className="sel" />Selected policy</span><span><i className="rnd" />Random</span></div>
                </div>
                <div className={`story-learner ${phase === 'update' && started && !done ? 'on' : ''}`}><RefreshCw size={14} />Learner refit</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
