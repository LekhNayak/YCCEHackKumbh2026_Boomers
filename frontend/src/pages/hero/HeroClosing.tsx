import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Reveal } from './Reveal'

const HONESTY = [
  'Retrospective: a Simulated Oracle reveals archived labels, never a wet lab.',
  'Two independent stages: a frozen predictor and a live learner.',
  'Held-out evaluation and a locked final partition the learner never sees.',
]

const PAGES = [
  { to: '/app/overview', label: 'Overview' },
  { to: '/app/predict', label: 'Prediction Explorer' },
  { to: '/app/lab', label: 'Active Learning Lab' },
  { to: '/app/uncertainty', label: 'Uncertainty Analysis' },
  { to: '/app/evaluation', label: 'Evaluation' },
]

export function HonestyStrip() {
  return (
    <Reveal className="hero-honesty">
      <ul className="hero-honesty__list">
        {HONESTY.map((line) => (
          <li key={line} className="hero-honesty__item">
            {line}
          </li>
        ))}
      </ul>
    </Reveal>
  )
}

export function ClosingBand() {
  return (
    <Reveal className="hero-closing">
      <div className="hero-closing__inner">
        <h2 className="hero-h2">Explore the dashboard</h2>
        <p className="hero-closing__copy">Predictions, the learning loop, uncertainty and evaluation, on the archived data.</p>
        <Link to="/app/overview" className="btn btn-primary hero-cta">
          Open the dashboard
          <ArrowRight size={16} />
        </Link>
      </div>
    </Reveal>
  )
}

export function HeroFooter() {
  return (
    <footer className="hero-footer">
      <div className="hero-footer__grid">
        <div className="hero-footer__col">
          <h3 className="hero-footer__head">Project</h3>
          <p className="hero-footer__name">The Virtual Cell</p>
          <p className="hero-footer__blurb">A retrospective simulation of cellular responses to genetic perturbations.</p>
        </div>
        <div className="hero-footer__col">
          <h3 className="hero-footer__head">Dashboard pages</h3>
          <ul className="hero-footer__links">
            {PAGES.map((p) => (
              <li key={p.to}>
                <Link to={p.to} className="hero-footer__link">
                  {p.label}
                  <ArrowRight size={14} />
                </Link>
              </li>
            ))}
          </ul>
        </div>
        <div className="hero-footer__col">
          <h3 className="hero-footer__head">Notes</h3>
          <ul className="hero-footer__notes">
            <li>Illustrations on this page are schematic, not results.</li>
            <li>The Simulated Oracle replays archived labels only.</li>
            <li>Stage 1 and Stage 2 numbers are never compared.</li>
          </ul>
        </div>
      </div>
    </footer>
  )
}
