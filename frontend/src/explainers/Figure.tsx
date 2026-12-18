import type { ReactNode } from 'react'

// A stageshow demo with its caption outside the stage: every illustration is labelled.
export function Figure({ children }: { children: ReactNode }) {
  return (
    <figure className="ex-fig">
      {children}
      <figcaption className="ex-caption">Illustration</figcaption>
    </figure>
  )
}
