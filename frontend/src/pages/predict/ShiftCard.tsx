import { useState } from 'react'
import { RankedBars, type RankedItem } from '../../components/charts'
import { Card } from '../../components/ui'
import type { PredictionRun } from '../../api/types'
import { fmt, fmtSigned } from '../../lib/format'

interface Props {
  run: PredictionRun
  /** Indices into run.shifts that are charted, already in display order. */
  rows: number[]
  k: number
  hideSelf: boolean
  onHideSelf: (v: boolean) => void
}

export function ShiftCard({ run, rows, k, hideSelf, onHideSelf }: Props) {
  const [picked, setPicked] = useState<number | null>(null)
  const items: RankedItem[] = rows.map(i => {
    const s = run.shifts[i]
    return { key: String(i), label: s.symbol, sub: s.gene_id, value: s.delta, badge: s.is_self ? 'target' : undefined }
  })
  const sel = picked !== null && rows.includes(picked) ? run.shifts[picked] : null

  return (
    <Card
      title="Predicted expression shift"
      tour="shift-chart"
      className="predict-wide"
      aside={
        <label className="predict-switch">
          <input type="checkbox" role="switch" checked={hideSelf} onChange={e => onHideSelf(e.target.checked)} />
          Hide own transcript
        </label>
      }
    >
      <p className="xs muted">Ranked predicted effects (delta vs non-targeting control). Not statistical significance calls.</p>
      <RankedBars
        items={items}
        selectedKey={picked !== null && sel ? String(picked) : null}
        onSelect={key => setPicked(Number(key))}
        caption={`Top ${k} positive and top ${k} negative predicted effects for ${run.target.symbol}, ordered by magnitude.`}
      />
      {sel && (
        <dl className="predict-strip">
          <div><dt className="label-micro">Gene</dt><dd>{sel.symbol}</dd></div>
          <div><dt className="label-micro">Gene id</dt><dd>{sel.gene_id}</dd></div>
          <div><dt className="label-micro">Signed delta</dt><dd>{fmtSigned(sel.delta)}</dd></div>
          <div><dt className="label-micro">Magnitude</dt><dd>{fmt(Math.abs(sel.delta))}</dd></div>
          <div><dt className="label-micro">Own transcript</dt><dd>{sel.is_self ? 'Yes' : 'No'}</dd></div>
        </dl>
      )}
    </Card>
  )
}
