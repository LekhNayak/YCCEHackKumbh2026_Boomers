// Ten round circles under a learning curve; circle n fills when round n is reached.
export function RoundTrack({ round, className = '' }: { round: number; className?: string }) {
  return (
    <div className={`ex-track ${className}`.trim()}>
      <span className="ex-track__label">Round</span>
      <div className="ex-track__rail">
        {Array.from({ length: 10 }, (_, i) => (
          <span key={i} className="ex-track__dot" data-on={i < round || undefined} />
        ))}
      </div>
    </div>
  )
}
