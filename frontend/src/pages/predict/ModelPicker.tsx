import { ProgressLoader } from '../../components/ProgressLoader'
import { Notice, Select, Unavailable } from '../../components/ui'
import { modelLabel } from '../../lib/format'

interface Props {
  value: string
  options: string[]
  loading: boolean
  error: string | null
  missingCheckpoint: string | null
  onChange: (name: string) => void
}

export function ModelPicker({ value, options, loading, error, missingCheckpoint, onChange }: Props) {
  return (
    <div className="predict-section">
      <Select label="Model" value={value} onChange={e => onChange(e.target.value)}>
        {options.map(n => <option key={n} value={n}>{modelLabel(n)}</option>)}
      </Select>
      <ProgressLoader active={loading} expectedSec={9} compact steps={[{ at: 0, label: 'Reading the dataset' }, { at: 45, label: 'Loading the checkpoint' }, { at: 80, label: 'Listing held-out targets' }]} />
      {missingCheckpoint && <Unavailable what="Stage 1 checkpoint" requires={[missingCheckpoint]} />}
      {error && <Notice tone="bad">{error}</Notice>}
    </div>
  )
}
