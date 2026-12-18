import type { ReactNode } from 'react'
import { AcquireDemo, LearnDemo, PredictDemo } from '../../explainers'
import { useReveal } from './Reveal'

// Three stages, one demo each. The timeline dot turns ink as its step scrolls in.
const STEPS = [
  { title: 'Predict', line: 'The frozen predictor scores unseen genetic perturbations.', Demo: PredictDemo },
  { title: 'Choose', line: 'An acquisition policy picks the next batch to label.', Demo: AcquireDemo },
  { title: 'Learn', line: 'The learner retrains on each round of revealed labels.', Demo: LearnDemo },
]

export function HowItWorks() {
  return (
    <section className="hero-band hero-how" id="how-it-works">
      <h2 className="hero-h2">How it works</h2>
      <ol className="hero-steps">
        {STEPS.map(({ title, line, Demo }) => (
          <Step key={title} title={title} line={line}>
            <Demo />
          </Step>
        ))}
      </ol>
    </section>
  )
}

function Step({ title, line, children }: { title: string; line: string; children: ReactNode }) {
  const { ref, seen } = useReveal<HTMLLIElement>()
  return (
    <li ref={ref} className="hero-step hero-reveal" data-in={seen || undefined}>
      <span className="hero-step__dot" aria-hidden="true" />
      <h3 className="hero-step__title">{title}</h3>
      <p className="hero-step__copy">{line}</p>
      <div className="hero-step__demo">{children}</div>
    </li>
  )
}
