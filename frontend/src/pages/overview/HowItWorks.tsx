import { AcquireDemo, LearnDemo, PredictDemo } from '../../explainers'
import { Card } from '../../components/ui'

const STEPS = [
  { title: 'Predict', caption: 'Ask the model for a held-out perturbation’s effect.', Demo: PredictDemo },
  { title: 'Choose', caption: 'The policy picks 20 targets; the Oracle reveals their labels.', Demo: AcquireDemo },
  { title: 'Learn', caption: 'Refit, then re-score on held-out targets.', Demo: LearnDemo },
]

export function HowItWorks() {
  return (
    <div className="overview-how">
      {STEPS.map(({ title, caption, Demo }) => (
        <Card key={title} title={title}>
          <div className="overview-demo"><Demo /></div>
          <p className="xs muted">{caption}</p>
        </Card>
      ))}
    </div>
  )
}
