import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { Activity, BarChart3, FlaskConical, GraduationCap, LayoutDashboard, Menu, MessageSquare, PanelLeft, PanelRight, ScanSearch, Sparkles, X } from 'lucide-react'
import { useApp } from '../state/app'
import { ModeBadge, Segmented } from '../components/ui'
import { useSim } from '../state/sim'
import { ChatPanel } from './ChatPanel'
import { Tour } from './Tour'

const NAV = [
  { to: '/app/overview', label: 'Overview', sub: 'Mission control', icon: LayoutDashboard },
  { to: '/app/predict', label: 'Prediction Explorer', sub: 'Stage 1', icon: ScanSearch },
  { to: '/app/lab', label: 'Active Learning Lab', sub: 'Stage 2', icon: FlaskConical },
  { to: '/app/uncertainty', label: 'Uncertainty Analysis', sub: 'Error signals', icon: Activity },
  { to: '/app/evaluation', label: 'Evaluation', sub: 'Honest scores', icon: BarChart3 },
]

const useWide = (q: string) => {
  const [m, setM] = useState(() => window.matchMedia(q).matches)
  useEffect(() => { const mq = window.matchMedia(q); const f = () => setM(mq.matches); mq.addEventListener('change', f); return () => mq.removeEventListener('change', f) }, [q])
  return m
}

function SideStatus() {
  const { line } = useApp()
  const { shown, total, state } = useSim()
  const labelled = (state?.fixed?.initial ?? 300) + (state?.fixed?.batch ?? 20) * shown
  return (
    <div className="side-status">
      <div className="label-micro">Current run</div>
      <dl>
        <div><dt>Cell line</dt><dd>{line}</dd></div>
        <div><dt>Mode</dt><dd><ModeBadge size="sm" /></dd></div>
        <div><dt>Round</dt><dd className="tnum">{shown} / {total}</dd></div>
        <div><dt>Labelled</dt><dd className="tnum">{labelled}</dd></div>
      </dl>
      <span className="side-status__bar"><span style={{ width: `${(shown / total) * 100}%` }} /></span>
    </div>
  )
}

export function Shell() {
  const { line, setLine, config, chatOpen, setChatOpen, setTourOpen } = useApp()
  const desktop = useWide('(min-width: 1024px)')
  const wide = useWide('(min-width: 1280px)')
  const [collapsed, setCollapsed] = useState(!wide)
  const [drawer, setDrawer] = useState(false)
  const { pathname, search } = useLocation()
  const navigate = useNavigate()
  const current = NAV.find(n => pathname.startsWith(n.to))
  useEffect(() => { setCollapsed(!wide) }, [wide])
  useEffect(() => { setDrawer(false) }, [pathname])
  useEffect(() => {   // the landing page links here with ?tour=1
    if (new URLSearchParams(search).get('tour') === '1') { setTourOpen(true); navigate(pathname, { replace: true }) }
  }, [search, pathname, navigate, setTourOpen])
  useEffect(() => {
    if (!drawer) return
    const k = (e: KeyboardEvent) => e.key === 'Escape' && setDrawer(false)
    window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k)
  }, [drawer])

  const rail = (isCollapsed: boolean) => (
    <aside className="side-panel panel" data-collapsed={isCollapsed} data-tour="nav">
      <div>
        <div className="side-head">
          <Link to="/" className="brand" title="Back to the introduction">
            <span className="logo"><Sparkles size={13} strokeWidth={2} /></span>
            {!isCollapsed && <span><b>The Virtual Cell</b><small>Flight simulator for living cells</small></span>}
          </Link>
          {desktop
            ? <button className="btn btn-ghost icon" onClick={() => setCollapsed(!isCollapsed)} aria-label={isCollapsed ? 'Expand the sidebar' : 'Collapse the sidebar'}>{isCollapsed ? <PanelRight size={18} /> : <PanelLeft size={18} />}</button>
            : <button className="btn btn-ghost icon" onClick={() => setDrawer(false)} aria-label="Close the menu"><X size={18} /></button>}
        </div>
        <nav className="nav-list" aria-label="Primary">
          {NAV.map(n => (
            <NavLink key={n.to} to={n.to} className="nav-item" title={isCollapsed ? n.label : undefined}>
              <n.icon size={20} />{!isCollapsed && <span className="truncate">{n.label}</span>}
            </NavLink>
          ))}
        </nav>
        {!isCollapsed && <SideStatus />}
      </div>
      {!isCollapsed && (
        <div className="side-foot">
          <p className="xs muted">Retrospective simulation. A <b>Simulated Oracle</b> reveals archived labels; no wet-lab work is run.</p>
        </div>
      )}
    </aside>
  )

  return (
    <div className="shell">
      {desktop && <div className="side-wrap" style={{ width: collapsed ? 'var(--sidebar-w-collapsed)' : 'var(--sidebar-w)' }}>{rail(collapsed)}</div>}
      {!desktop && drawer && (<><div className="scrim" onClick={() => setDrawer(false)} /><div className="drawer" role="dialog" aria-modal="true" aria-label="Menu">{rail(false)}</div></>)}
      <main className="main">
        <div className="crumb-wrap">
          <div className="crumb panel">
            {!desktop && <button className="btn btn-ghost icon" onClick={() => setDrawer(true)} aria-label="Open the menu"><Menu size={20} /></button>}
            <nav aria-label="Breadcrumb"><ol className="crumbs">
              <li className="par">Virtual Cell</li><li className="sep" aria-hidden>/</li>
              <li aria-current="page" className="cur">{current?.label ?? 'Dashboard'}</li>
            </ol></nav>
            <div className="spacer" />
            <ModeBadge />
            <div style={{ width: 168 }} data-tour="line-switch">
              <Segmented value={line} onChange={setLine} name="line" options={(config?.datasets ?? ['K562', 'RPE1']).map(d => ({ value: d, label: d }))} />
            </div>
            <button className="btn btn-outline sm" onClick={() => setTourOpen(true)}><GraduationCap size={15} /><span className="hide-sm">Tutorial</span></button>
            <button className="btn btn-primary sm" onClick={() => setChatOpen(!chatOpen)} data-tour="chat-button" aria-pressed={chatOpen}><MessageSquare size={15} /><span className="hide-sm">Assistant</span></button>
          </div>
        </div>
        <div className="body-row">
          <div className="scroll"><Outlet /></div>
          {chatOpen && <ChatPanel />}
        </div>
      </main>
      <Tour />
    </div>
  )
}
