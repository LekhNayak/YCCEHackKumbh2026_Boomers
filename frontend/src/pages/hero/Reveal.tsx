import { useEffect, useRef, useState, type ReactNode } from 'react'
import { prefersReducedMotion } from '../../lib/format'

// Marks its element once it first scrolls into view; CSS fades it up once.
// Under reduced motion it is shown at once.
export function useReveal<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [seen, setSeen] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    if (prefersReducedMotion() || !('IntersectionObserver' in window)) {
      setSeen(true)
      return
    }
    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry?.isIntersecting) {
          setSeen(true)
          io.disconnect()
        }
      },
      { threshold: 0.15 },
    )
    io.observe(el)
    return () => io.disconnect()
  }, [])
  return { ref, seen }
}

export function Reveal({ className, children }: { className: string; children: ReactNode }) {
  const { ref, seen } = useReveal<HTMLElement>()
  return (
    <section ref={ref} className={`hero-reveal ${className}`} data-in={seen || undefined}>
      {children}
    </section>
  )
}
