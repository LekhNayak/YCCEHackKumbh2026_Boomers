import { useMemo, useState } from 'react'
import { Search } from 'lucide-react'
import type { DevTarget } from '../../api/types'
import { Select } from '../../components/ui'

export function TargetPicker({ items, value, onChange }: { items: DevTarget[]; value: number | null; onChange: (index: number) => void }) {
  const [query, setQuery] = useState('')
  const options = useMemo(() => {
    const q = query.trim().toLowerCase()
    const hits = items.filter(t => !q || `${t.symbol} ${t.key}`.toLowerCase().includes(q))
    const current = items.find(t => t.index === value)
    return current && !hits.includes(current) ? [current, ...hits] : hits
  }, [items, query, value])
  return (
    <div className="stack">
      <div className="search">
        <Search size={14} />
        <input type="search" aria-label="Search targets" placeholder="Search symbol or key" value={query} onChange={e => setQuery(e.target.value)} />
      </div>
      <Select label="Target" value={value ?? ''} disabled={items.length === 0} onChange={e => onChange(Number(e.target.value))}>
        {options.map(t => <option key={t.index} value={t.index}>{t.symbol} — {t.key}</option>)}
      </Select>
    </div>
  )
}
