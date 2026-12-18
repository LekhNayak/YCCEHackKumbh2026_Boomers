import { fmt, fmtSigned } from '../../lib/format'
import type { SplitLine } from './archive'

export function SplitsBlock({ splits }: { splits: SplitLine[] }) {
  return (
    <div className="eval-splits-block">
      <span className="label-micro">Six development splits · calibrated comparison</span>
      <div className="eval-splits">
        {splits.map(s => (
          <div key={s.dataset} className="tile eval-split">
            <div className="hstack">
              <b>{s.dataset}</b>
              <span className="xs muted">Calibrated Hybrid {fmt(s.selected, 4)} · Random {fmt(s.random, 4)} · Ridge-Linear {fmt(s.ridge, 4)}</span>
            </div>
            <div className="big-num">{fmtSigned(s.gain, 4)} <span className="xs muted">mean gain ± {fmt(s.gainSd, 4)}</span></div>
            <div className="xs">Positive splits: {s.wins}/{s.n}</div>
            <div className="eval-gains">
              {s.splitGains.map((g, i) => (
                <span key={`${s.dataset}-${i}`} className="eval-tag">seed {g.seed ?? 'n/a'} {fmtSigned(g.gain, 4)}</span>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
