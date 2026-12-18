import { useEffect, useId, useState } from 'react'
import { Link } from 'react-router-dom'
import type { SimState } from '../../api/types'
import { Card, Empty, Loading, ModeBadge, Notice, Segmented, Select } from '../../components/ui'
import { armLabel } from '../../lib/format'
import { useSim } from '../../state/sim'
import { BlockReadout, Trend, type UncKind } from './Stage2Block'
import { useArmBlocks } from './useArmBlocks'

export function Stage2Panel() {
  const { state, mode, shown } = useSim()
  return (
    <Card title="Simulated Oracle, round by round" tour="unc-stage2" aside={<ModeBadge size="sm" />}>
      {state && mode !== 'idle' ? (
        <Stage2Body state={state} shown={shown} />
      ) : (
        <Empty title="Run or replay a simulation first">
          <Link className="btn btn-outline sm" to="/app/lab">Open Active Learning Lab</Link>
        </Empty>
      )}
    </Card>
  )
}

function Stage2Body({ state, shown }: { state: SimState; shown: number }) {
  const arms = ['selected', ...(state.random_arms ?? []).filter(a => a.startsWith('random:'))]
  const [picked, setPicked] = useState('selected')
  const arm = arms.includes(picked) ? picked : 'selected'
  const [round, setRound] = useState(shown)
  const [kind, setKind] = useState<UncKind>('calibrated')
  const sliderId = useId()

  useEffect(() => { setRound(shown) }, [shown])
  const r = Math.min(round, shown)
  const blocks = useArmBlocks(state, arm, r, shown)
  const cur = blocks.rounds[r]
  const block = cur?.uncertainty[kind]

  const trend = <Trend blocks={blocks} kind={kind} shown={shown} />
  let readout
  if (!cur) {
    readout = blocks.error ? <Notice tone="bad">{blocks.error}</Notice>
      : blocks.busy ? (
        <div className="stack">
          <Notice tone="warn">The backend is busy with another computation. Retrying shortly.</Notice>
          <button type="button" className="btn btn-outline sm" onClick={blocks.retry}>Retry now</button>
        </div>
      ) : <Loading label={`Loading round ${r}…`} />
  } else if (!block) {
    readout = <Notice>This block is not stored for this run.</Notice>
  } else {
    readout = <BlockReadout kind={kind} block={block} trend={trend} />
  }

  return (
    <div className="stack">
      <div className="unc-controls">
        <Select label="Arm" value={arm} onChange={e => setPicked(e.target.value)}>
          {arms.map(a => <option key={a} value={a}>{armLabel(a, state.config?.policy)}</option>)}
        </Select>
        <div className="stack">
          <span className="label-micro">Estimate</span>
          <Segmented<UncKind>
            value={kind}
            onChange={setKind}
            options={[{ value: 'calibrated', label: 'Calibrated estimate' }, { value: 'raw', label: 'Raw spread' }]}
          />
        </div>
      </div>
      <div className="unc-round">
        <label htmlFor={sliderId} className="label-micro">Round {r} · {300 + 20 * r} labels</label>
        <input id={sliderId} type="range" min={0} max={shown} step={1} value={r} onChange={e => setRound(Number(e.target.value))} />
      </div>
      {readout}
      {!(cur && block) && trend}
      <details className="unc-details">
        <summary>Calibration note</summary>
        <p>The calibrated map was fitted on the 300 initial labels only and is not refit as labels are added.</p>
      </details>
    </div>
  )
}
