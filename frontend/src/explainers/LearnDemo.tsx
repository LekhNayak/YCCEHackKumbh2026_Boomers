import { Bar, Stage, Window, type Act } from '../vendor/stageshow'
import { CurveChart } from './CurveChart'
import { Figure } from './Figure'
import { RoundTrack } from './RoundTrack'

// Learning, illustrated: the curve draws out round by round, and each round
// circle fills as the curve reaches it. No axes, no numbers.

type S = { round: number; fade: boolean }
const START: S = { round: 0, fade: false }

async function script(a: Act<S>) {
  await a.wait(500)
  for (let r = 1; r <= 10; r++) {
    await a.set({ round: r })
    await a.wait(800)
  }
  await a.wait(2000)
  await a.set({ fade: true })
  await a.wait(500)
  await a.snap({ ...START, fade: true })
  await a.set({ fade: false })
  await a.wait(400)
}

export function LearnDemo() {
  return (
    <Figure>
      <Stage<S>
        className="ex-learn"
        width={480}
        height={300}
        fill
        compact={{ below: 440, width: 358, height: 224 }}
        initial={START}
        poster={{ round: 10, fade: false }}
        script={script}
        play="loop"
        theme="light"
        palette="mono"
        accent="#252525"
        fidelity="standard"
      >
        {(s, _rect, layout) => (
          <Window className="ex-win ex-learn__win" data-layout={layout}>
            <div className="ex-learn__body">
              <div className="ex-learn__head">
                <Bar w={84} h={6} tone={3} />
                <span className="ex-learn__legend">
                  <span className="ex-learn__swatch ex-learn__swatch--selected" />
                  <Bar w={36} h={5} tone={3} />
                  <span className="ex-learn__swatch ex-learn__swatch--random" />
                  <Bar w={36} h={5} tone={3} />
                </span>
              </div>
              <div className="ex-learn__plot" data-fade={s.fade || undefined}>
                <CurveChart progress={s.round / 10} />
                <span className="ex-learn__base" />
                <RoundTrack round={s.round} className="ex-learn__track" />
              </div>
            </div>
          </Window>
        )}
      </Stage>
    </Figure>
  )
}
