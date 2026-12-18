import { useState } from 'react'
import { Search } from 'lucide-react'
import type { DevTarget } from '../../api/types'
import { Notice } from '../../components/ui'

const CAP = 200

interface Props {
  targets: DevTarget[] | null
  error: string | null
  selected: DevTarget | null
  ready: boolean
  onSelect: (t: DevTarget) => void
}

export function TargetPicker({ targets, error, selected, ready, onSelect }: Props) {
  const [query, setQuery] = useState('')
  const all = targets ?? []
  const q = query.trim().toLowerCase()
  const matches = q ? all.filter(t => t.symbol.toLowerCase().includes(q) || t.key.toLowerCase().includes(q)) : all
  const status = !ready ? 'Load a checkpoint to list targets.' : targets ? `${all.length} held-out development targets` : 'Loading targets…'

  return (
    <div className="predict-section">
      <div className="predict-section-head">
        <span className="label-micro">Held-out targets</span>
        <p className="xs muted" aria-live="polite">{status}</p>
      </div>
      <p className="predict-note">Only supported rows of the loaded panel can be queried (index-based, transductive). “Unseen” means held out from training, not a novel gene.</p>
      {error && <Notice tone="bad">{error}</Notice>}
      <label className="search">
        <Search size={14} aria-hidden />
        <input
          type="search"
          aria-label="Filter targets by symbol or key"
          placeholder="Symbol or key"
          value={query}
          disabled={!targets}
          onChange={e => setQuery(e.target.value)}
        />
      </label>
      {targets && (
        <div className="predict-target-list">
          {matches.slice(0, CAP).map(t => (
            <button
              key={t.index}
              type="button"
              className="row predict-target"
              aria-pressed={selected?.index === t.index}
              onClick={() => onSelect(t)}
            >
              <span className="predict-target-sym">{t.symbol}</span>
              <span className="predict-target-key">{t.key}</span>
            </button>
          ))}
        </div>
      )}
      {matches.length > CAP && <p className="xs muted">Showing {CAP} of {matches.length} matches. Refine the search.</p>}
      {targets && matches.length === 0 && <p className="xs muted">No target matches “{query}”.</p>}
    </div>
  )
}
