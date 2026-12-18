import { AlertTriangle } from 'lucide-react'
import { fmt, fmtSigned, modelLabel, policyLabel } from '../../lib/format'
import type { ArchiveRun } from './archive'

function ResultTag({ gain }: { gain: number }) {
  if (gain > 0) return <span className="eval-tag">Selected above Random</span>
  if (gain < 0) return <span className="eval-tag below"><AlertTriangle size={12} aria-hidden />Selected below Random</span>
  return <span className="eval-tag">Level with Random</span>
}

export function ArchiveTable({ runs }: { runs: ArchiveRun[] }) {
  return (
    <div className="eval-table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th className="eval-left">Dataset</th>
            <th className="eval-left">Run</th>
            <th className="eval-left">Policy</th>
            <th className="eval-left">Model</th>
            <th>Split seed</th>
            <th className="eval-left">Split mode</th>
            <th>Random seeds</th>
            <th title="PDS ALC-AUC of the selected policy">Selected ALC-AUC</th>
            <th title="PDS ALC-AUC, mean ± SD over Random arms">Random ALC-AUC</th>
            <th>Gain (Selected − Random)</th>
            <th className="eval-left">Result</th>
            <th>ρ raw → calibrated</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r, i) => (
            <tr key={`${r.sourceId}-${r.dataset}-${i}`}>
              <td className="eval-left">{r.dataset}</td>
              <td className="eval-left">{r.source}</td>
              <td className="eval-left">{r.policy ? policyLabel(r.policy) : 'n/a'}</td>
              <td className="eval-left">{r.model ? modelLabel(r.model) : 'n/a'}</td>
              <td>{r.splitSeed ?? 'n/a'}</td>
              <td className="eval-left">{r.splitMode ?? 'n/a'}</td>
              <td>{r.randomSeeds ?? 'n/a'}</td>
              <td>{fmt(r.selected, 4)}</td>
              <td>{fmt(r.randomMean, 4)} ± {fmt(r.randomSd, 4)}</td>
              <td>{fmtSigned(r.gain, 4)}</td>
              <td className="eval-left"><ResultTag gain={r.gain} /></td>
              <td>{fmt(r.rhoRaw, 3)} → {fmt(r.rhoCal, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
