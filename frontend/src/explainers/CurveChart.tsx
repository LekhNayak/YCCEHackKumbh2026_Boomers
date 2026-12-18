// Two learning curves with no axes and no numbers: the selected run (ink) and a
// random baseline (lighter). `progress` 0..1 draws both out together.
const SELECTED = 'M0 132 C 50 130 90 114 140 106 S 240 72 290 56 S 360 30 400 20'
const RANDOM = 'M0 120 C 40 126 80 98 130 112 S 220 128 270 114 S 350 94 400 106'

export function CurveChart({ progress }: { progress: number }) {
  const offset = 100 - Math.min(1, Math.max(0, progress)) * 100
  return (
    <svg className="ex-curve" viewBox="0 0 400 150" preserveAspectRatio="none" aria-hidden="true">
      <path className="ex-curve__random" d={RANDOM} pathLength={100} style={{ strokeDashoffset: offset }} />
      <path className="ex-curve__selected" d={SELECTED} pathLength={100} style={{ strokeDashoffset: offset }} />
    </svg>
  )
}
