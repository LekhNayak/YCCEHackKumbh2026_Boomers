import { AcquireDemo, LearnDemo, PredictDemo } from '../../explainers'
import { Card } from '../../components/ui'

const STEPS = [
  { title: 'Predict', caption: 'Ask the frozen model for the effect of a held-out perturbation.', Demo: PredictDemo },
  { title: 'Choose', caption: 'The policy picks 20 targets; the Simulated Oracle reveals their archived labels.', Demo: AcquireDemo },
  { title: 'Learn', caption: 'The learner refits and the held-out score is measured again.', Demo: LearnDemo },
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
