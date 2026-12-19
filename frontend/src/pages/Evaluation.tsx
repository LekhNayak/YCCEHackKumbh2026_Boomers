import { PageHead } from '../components/ui'
import { CostSection } from './evaluation/CostSection'
import { Stage1Section } from './evaluation/Stage1Section'
import { Stage2Section } from './evaluation/Stage2Section'
import { ArchiveSection } from './evaluation/ArchiveSection'
import './Evaluation.css'

export function Evaluation() {
  return (
    <div className="page eval-page">
      <PageHead
        title="Evaluation & Comparison"
        sub="Held-out scores. Stage 1 and Stage 2 use different protocols and are never compared."
      />
      <CostSection />
      <Stage1Section />
      <Stage2Section />
      <ArchiveSection />
    </div>
  )
}
