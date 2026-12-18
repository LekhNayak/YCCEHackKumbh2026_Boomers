import type { ReactNode } from 'react'

export function SectionHead({ chip, title, aside }: { chip: string; title: string; aside?: ReactNode }) {
  return (
    <header className="eval-head">
      <span className="chip dark eval-chip">{chip}</span>
      <h2 className="eval-title">{title}</h2>
      {aside && <div className="eval-aside">{aside}</div>}
    </header>
  )
}
