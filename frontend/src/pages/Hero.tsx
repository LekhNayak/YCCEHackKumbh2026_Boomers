import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router-dom'
import { HeroNav } from './hero/HeroNav'
import { ScrollStory } from './hero/ScrollStory'
import { HowItWorks } from './hero/HowItWorks'
import { ClosingBand, HeroFooter, HonestyStrip } from './hero/HeroClosing'
import './Hero.css'

// Landing page, outside the app shell. Every band spans the full width; text
// blocks take a max-width, the layouts do not.
export function Hero() {
  return (
    <div className="hero-page">
      <HeroNav />
      <main>
        <section className="hero-band hero-intro">
          <div className="hero-intro__text">
            <span className="chip">Flight simulator for living cells</span>
            <h1 className="hero-title">The Virtual Cell</h1>
            <h2 className="hero-lede">
              Predicting cellular responses to unseen genetic perturbations and choosing the next experiments through active learning.
            </h2>
            <div className="hero-ctas">
              <Link to="/app/overview" className="btn btn-primary hero-cta">
                Open the dashboard
                <ArrowRight size={16} />
              </Link>
              <Link to="/app/lab" className="btn btn-outline hero-cta">
                Watch the active-learning loop
              </Link>
            </div>
          </div>
        </section>
        <ScrollStory />
        <HowItWorks />
        <HonestyStrip />
        <ClosingBand />
      </main>
      <HeroFooter />
    </div>
  )
}
