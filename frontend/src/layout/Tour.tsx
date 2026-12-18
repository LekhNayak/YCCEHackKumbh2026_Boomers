import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { ArrowLeft, ArrowRight, X } from 'lucide-react'
import { GLOBAL_STEPS, TOURS, type TourStep } from './tours'
import { useApp } from '../state/app'

interface Rect { x: number; y: number; w: number; h: number }
const PAD = 6

/** Spotlight tour. Steps for the current page; the last step offers the next page. */
export function Tour() {
  const { tourOpen, setTourOpen } = useApp()
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const pageIdx = Math.max(0, TOURS.findIndex(t => pathname.startsWith(t.route)))
  const [page, setPage] = useState(pageIdx)
  const [i, setI] = useState(0)
  const [rect, setRect] = useState<Rect | null>(null)
  const [missing, setMissing] = useState(false)
  const card = useRef<HTMLDivElement>(null)

  useEffect(() => { if (tourOpen) { setPage(pageIdx); setI(0) } }, [tourOpen]) // eslint-disable-line react-hooks/exhaustive-deps
  const tour = TOURS[page]
  const steps: TourStep[] = useMemo(() => [...tour.steps, ...(page === 0 ? GLOBAL_STEPS : [])], [tour, page])
  const step = steps[i]
  const isLastStep = i === steps.length - 1
  const nextPage = TOURS[page + 1]

  const measure = useCallback(() => {
    const el = document.querySelector<HTMLElement>(`[data-tour="${step.target}"]`)
    if (!el) { setRect(null); return false }
    el.scrollIntoView({ block: 'nearest', inline: 'nearest' })
    const r = el.getBoundingClientRect()
    setRect({ x: r.left, y: r.top, w: r.width, h: r.height })
    return true
  }, [step.target])

  // Wait for a step's target to exist (route change, data loading), then follow it on resize/scroll.
  useLayoutEffect(() => {
    if (!tourOpen) return
    if (!pathname.startsWith(tour.route)) { navigate(tour.route); return }
    setMissing(false)
    let tries = 0, raf = 0
    const find = () => {
      if (measure()) { setMissing(false); return }
      if (++tries > 40) { setMissing(true); return }
      raf = window.setTimeout(find, 100)
    }
    find()
    const on = () => measure()
    window.addEventListener('resize', on); window.addEventListener('scroll', on, true)
    return () => { clearTimeout(raf); window.removeEventListener('resize', on); window.removeEventListener('scroll', on, true) }
  }, [tourOpen, step, tour, pathname, measure, navigate])

  const close = useCallback(() => setTourOpen(false), [setTourOpen])
  const next = useCallback(() => {
    if (!isLastStep) setI(i + 1)
    else if (nextPage) { setPage(page + 1); setI(0) }
    else close()
  }, [isLastStep, i, nextPage, page, close])
  const back = useCallback(() => { if (i > 0) setI(i - 1); else if (page > 0) { setPage(page - 1); setI(TOURS[page - 1].steps.length - 1) } }, [i, page])

  useEffect(() => {
    if (!tourOpen) return
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') close(); if (e.key === 'ArrowRight') next(); if (e.key === 'ArrowLeft') back() }
    window.addEventListener('keydown', k); card.current?.focus()
    return () => window.removeEventListener('keydown', k)
  }, [tourOpen, close, next, back])

  if (!tourOpen) return null
  const vw = window.innerWidth, vh = window.innerHeight, W = Math.min(340, vw - 24)
  let left = (vw - W) / 2, top = vh / 2 - 90
  if (rect) {
    const side = step.side ?? 'bottom', H = 170
    const cx = rect.x + rect.w / 2, cy = rect.y + rect.h / 2
    const place = { right: [rect.x + rect.w + 16, cy - H / 2], left: [rect.x - W - 16, cy - H / 2], bottom: [cx - W / 2, rect.y + rect.h + 16], top: [cx - W / 2, rect.y - H - 16] }[side]
    ;[left, top] = place
    if (left < 12 || left + W > vw - 12 || top < 12 || top + H > vh - 12) {         // no room on that side: park beside the spotlight
      left = Math.min(Math.max(12, cx - W / 2), vw - W - 12)
      top = rect.y + rect.h + 16 + H < vh ? rect.y + rect.h + 16 : Math.max(12, rect.y - H - 16)
    }
  }
  const globalPos = steps.length > 0 ? `${i + 1} / ${steps.length}` : ''
  return (
    <div className="tour" role="dialog" aria-modal="true" aria-label={`Tutorial: ${tour.name}`}>
      {rect
        ? <div className="tour-spot" style={{ left: rect.x - PAD, top: rect.y - PAD, width: rect.w + PAD * 2, height: rect.h + PAD * 2 }} />
        : <div className="tour-dim" />}
      <div className="tour-card" ref={card} tabIndex={-1} style={{ left, top, width: W }}>
        <div className="hstack" style={{ gap: 6 }}>
          <span className="label-micro">{tour.name} · {globalPos}</span>
          <button className="btn btn-ghost icon" style={{ marginLeft: 'auto', width: 24, height: 24 }} onClick={close} aria-label="Close tutorial"><X size={14} /></button>
        </div>
        <h3 style={{ fontSize: 16, fontWeight: 600, marginTop: 4 }}>{step.title}</h3>
        <p className="muted" style={{ marginTop: 4 }}>{missing ? 'This part appears once its data has loaded. ' : ''}{step.body}</p>
        <div className="hstack" style={{ marginTop: 14, justifyContent: 'space-between', flexWrap: 'nowrap' }}>
          <button className="btn btn-outline sm" onClick={back} disabled={i === 0 && page === 0}><ArrowLeft size={14} />Back</button>
          <button className="btn btn-primary sm" onClick={next}>
            {isLastStep ? (nextPage ? <>Next: {nextPage.name}<ArrowRight size={14} /></> : 'Done') : <>Next<ArrowRight size={14} /></>}
          </button>
        </div>
      </div>
    </div>
  )
}
