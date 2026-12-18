import { Link } from 'react-router-dom'
import { PageHead } from '../components/ui'
import { ArchitectureDiagram } from './overview/ArchitectureDiagram'
import { HowItWorks } from './overview/HowItWorks'
import { ImpactCase } from './overview/ImpactCase'
import { ResultsSummary } from './overview/ResultsSummary'
import { StatusStrip } from './overview/StatusStrip'
import './Overview.css'

export function Overview() {
  return (
    <div className="page overview">
      <PageHead
        title="The Virtual Cell"
        sub="Predicting cellular responses to unseen genetic perturbations and intelligently selecting the next experiments through active learning."
      >
        <Link to="/app/lab" className="btn btn-primary">Open Active Learning Lab</Link>
        <Link to="/app/predict" className="btn btn-outline">Prediction Explorer</Link>
      </PageHead>
      <StatusStrip />
      <ImpactCase />
      <ResultsSummary />
      <HowItWorks />
      <ArchitectureDiagram />
    </div>
  )
}
