import { Info } from 'lucide-react'
import { PageHead } from '../components/ui'
import { Stage1Panel } from './uncertainty/Stage1Panel'
import { Stage2Panel } from './uncertainty/Stage2Panel'
import './UncertaintyAnalysis.css'

export function UncertaintyAnalysis() {
  return (
    <div className="page">
      <PageHead title="Uncertainty Analysis" sub="An advisory signal about where predictions tend to be wrong. Stage 1 and Stage 2 are shown separately." />
      <div className="unc-grid">
        <Stage1Panel />
        <Stage2Panel />
      </div>
      <div className="notice unc-caveat" data-tour="unc-caveat" role="note">
        <Info size={14} />
        <div>
          <p>Advisory ranking signal, not a probability and not a reliability score. Evaluated on held-out perturbations from the same data pipeline; behaviour under external distribution shift has not been verified. Correlations are typically modest.</p>
          <p>The scatter and Spearman ρ should always be read together with any per-target number.</p>
        </div>
      </div>
    </div>
  )
}
