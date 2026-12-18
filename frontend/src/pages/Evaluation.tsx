import { PageHead } from '../components/ui'
import { Stage1Section } from './evaluation/Stage1Section'
import { Stage2Section } from './evaluation/Stage2Section'
import { ArchiveSection } from './evaluation/ArchiveSection'
import './Evaluation.css'

export function Evaluation() {
  return (
    <div className="page eval-page">
      <PageHead
        title="Evaluation & Comparison"
        sub="Held-out scores, reported honestly. Stage 1 and Stage 2 use different models, partitions and protocols; they are never compared with each other."
      />
      <Stage1Section />
      <Stage2Section />
      <ArchiveSection />
    </div>
  )
}
