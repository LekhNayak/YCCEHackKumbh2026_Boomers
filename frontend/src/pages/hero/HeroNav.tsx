import { Link } from 'react-router-dom'
import { Dna } from 'lucide-react'

// Two floating pill groups over the page: the mark on the left, the actions on the right.
export function HeroNav() {
  return (
    <header className="hero-nav">
      <div className="hero-nav__group">
        <span className="hero-nav__logo" aria-hidden="true">
          <Dna size={16} strokeWidth={2} />
        </span>
        <span className="hero-nav__brand">The Virtual Cell</span>
      </div>
      <nav className="hero-nav__group" aria-label="Site">
        <Link to="/app/overview?tour=1" className="btn btn-ghost hero-pill">
          Tutorial
        </Link>
        <Link to="/app/overview" className="btn btn-primary hero-pill">
          Open dashboard
        </Link>
      </nav>
    </header>
  )
}
