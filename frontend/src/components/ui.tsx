import { forwardRef, useId, type ReactNode, type SelectHTMLAttributes } from 'react'
import { AlertTriangle, Database, Info, Loader2, type LucideIcon } from 'lucide-react'
import { useSim } from '../state/sim'

type IconC = LucideIcon

export function Card({ title, icon: Icon, aside, children, className = '', flush = false, tour, sunken = false }:
  { title?: ReactNode; icon?: IconC; aside?: ReactNode; children: ReactNode; className?: string; flush?: boolean; tour?: string; sunken?: boolean }) {
  return (
    <section className={`card ${flush ? 'flush' : ''} ${sunken ? 'sunken' : ''} ${className}`} data-tour={tour}>
      {(title || aside) && (
        <header className="card-head" style={flush ? { padding: '14px 16px 0' } : undefined}>
          {Icon && <Icon size={16} className="ico" />}
          {title && <h3>{title}</h3>}
          {aside && <div className="aside">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

export function PageHead({ title, sub, children }: { title: string; sub?: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div><h1 className="page-title">{title}</h1>{sub && <p className="page-sub">{sub}</p>}</div>
      {children && <div className="hstack">{children}</div>}
    </header>
  )
}

export function Stat({ label, value, sub, icon: Icon }: { label: ReactNode; value: ReactNode; sub?: ReactNode; icon?: IconC }) {
  return (
    <div className="tile">
      <div className="label-micro hstack" style={{ gap: 6, flexWrap: 'nowrap' }}>{Icon && <Icon size={13} />}{label}</div>
      <div className="big-num" style={{ marginTop: 6 }}>{value}</div>
      {sub && <div className="xs muted" style={{ marginTop: 2 }}>{sub}</div>}
    </div>
  )
}

export function Segmented<T extends string | number>({ value, onChange, options, name, disabled }:
  { value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode }[]; name?: string; disabled?: boolean }) {
  const id = useId()
  return (
    <div className="seg" role="radiogroup">
      {options.map(o => (
        <label key={String(o.value)}>
          <input type="radio" name={name ?? id} checked={o.value === value} disabled={disabled} onChange={() => onChange(o.value)} />
          <span>{o.label}</span>
        </label>
      ))}
    </div>
  )
}

export const Select = forwardRef<HTMLSelectElement, SelectHTMLAttributes<HTMLSelectElement> & { label?: string; help?: string }>(
  function Select({ label, help, children, ...rest }, ref) {
    const id = useId()
    return (
      <div>
        {label && <label htmlFor={id} className="label-micro label">{label}</label>}
        <select id={id} ref={ref} className="field" {...rest}>{children}</select>
        {help && <p className="help">{help}</p>}
      </div>
    )
  })

export function Notice({ children, tone, icon: Icon = Info }: { children: ReactNode; tone?: 'warn' | 'bad'; icon?: IconC }) {
  return <div className={`notice ${tone ?? ''}`} role={tone === 'bad' ? 'alert' : undefined}><Icon size={14} /><div>{children}</div></div>
}

export function Empty({ icon: Icon = Database, title, children }: { icon?: IconC; title: string; children?: ReactNode }) {
  return <div className="empty"><Icon size={40} /><b>{title}</b>{children && <span className="xs" style={{ maxWidth: 360 }}>{children}</span>}</div>
}

export function Loading({ label }: { label: string }) {
  return <div className="empty" aria-live="polite"><Loader2 size={28} className="spin" /><span className="xs">{label}</span></div>
}

/** Explicit unavailable state: say what is required instead of showing an empty chart. */
export function Unavailable({ what, requires }: { what: string; requires?: string[] }) {
  return (
    <Empty icon={AlertTriangle} title={`${what} is unavailable`}>
      {requires?.length ? <>Required: {requires.map(r => <code key={r} style={{ margin: '0 3px' }}>{r}</code>)}</> : 'Check that the backend is running.'}
    </Empty>
  )
}

export function ModeBadge({ size = 'md' }: { size?: 'sm' | 'md' }) {
  const { mode, state, stage, playing, working } = useSim()
  const done = !!state?.status.complete
  const running = mode === 'live' && (stage !== 'idle' || playing || !!working)
  const cls = mode === 'live' ? (done ? 'chip outline' : 'chip dark') : mode === 'replay' ? 'chip warn' : 'chip outline'
  const label = mode === 'idle' ? 'IDLE' : `${mode.toUpperCase()}${done ? ' · COMPLETE' : ''}`
  return (
    <span className={cls} style={size === 'md' ? { fontSize: 12, padding: '4px 12px', fontWeight: 600 } : undefined} data-tour="mode-badge"
      title={mode === 'live' ? (done ? 'A live run that has finished all ten rounds' : 'Computed now on this machine') : mode === 'replay' ? 'A stored file; nothing is recomputed' : 'No run yet'}>
      {running && <span className="pulse" style={{ width: 7, height: 7, borderRadius: 9, background: '#FB2C36' }} />}
      {label}
    </span>
  )
}

export const SIM_NOTE = 'Retrospective simulation: a Simulated Oracle reveals archived labels. No wet-lab experiment is run.'
