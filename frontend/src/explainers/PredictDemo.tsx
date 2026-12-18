import { Bar, Button, Stage, Window, type Act } from '../vendor/stageshow'
import { Figure } from './Figure'

// Prediction Explorer, illustrated: pick a target, run inference, a ranked
// diverging chart grows from a zero line. Shapes only; the one word is the button.

type S = { sel: number; ran: boolean }
const START: S = { sel: 0, ran: false }

const ROWS = [64, 46, 72, 52, 60, 80, 44]
// Ranked effects, highest first. Stand-in shapes for two selections, not results.
const SHAPE_A = [0.92, 0.7, 0.5, 0.31, -0.12, -0.36, -0.58, -0.78]
const SHAPE_B = [0.78, 0.44, 0.2, -0.1, -0.22, -0.5, -0.66, -0.9]
const shapeFor = (sel: number) => (sel === 1 ? SHAPE_B : SHAPE_A)

async function script(a: Act<S>) {
  await a.wait(700)
  await a.click('row-4')
  await a.set({ sel: 4 })
  await a.wait(300)
  await a.click('run')
  await a.set({ ran: true })
  await a.wait(2800)
  await a.click('row-1')
  await a.set({ sel: 1, ran: false })
  await a.wait(500)
  await a.click('run')
  await a.set({ ran: true })
  await a.wait(2600)
  await a.click('row-0')
  await a.set(START)
  await a.wait(500)
}

export function PredictDemo() {
  return (
    <Figure>
      <Stage<S>
        className="ex-pred"
        width={480}
        height={300}
        fill
        compact={{ below: 440, width: 358, height: 224 }}
        initial={START}
        poster={{ sel: 4, ran: true }}
        script={script}
        play="loop"
        cursor={{ at: 'row-4', style: 'arrow' }}
        theme="light"
        palette="mono"
        accent="#252525"
        fidelity="standard"
      >
        {(s, _rect, layout) => (
          <>
            <Window className="ex-win ex-pred__win" data-layout={layout}>
              <div className="ex-pred__body">
                <aside className="ex-pred__list">
                  {ROWS.map((w, i) => (
                    <div key={i} className="ex-pred__row" data-target={`row-${i}`} data-selected={s.sel === i || undefined}>
                      <Bar w={w} h={6} tone={s.sel === i ? 5 : 3} />
                    </div>
                  ))}
                </aside>
                <section className="ex-pred__main">
                  <div className="ex-pred__top">
                    <Bar w={86} h={6} tone={3} />
                    <Button data-target="run" variant="primary" size="small">
                      Run inference
                    </Button>
                  </div>
                  <div className="ex-pred__chart">
                    <span className="ex-pred__zero" />
                    {shapeFor(s.sel).map((v, i) => {
                      const side = v < 0 ? 'neg' : 'pos'
                      return (
                        <div key={i} className="ex-pred__line">
                          <span className="ex-pred__half ex-pred__half--neg">
                            {side === 'neg' && (
                              <span className="ex-pred__bar ex-pred__bar--neg" data-on={s.ran || undefined} style={{ ['--m' as string]: Math.abs(v), ['--i' as string]: i }} />
                            )}
                          </span>
                          <span className="ex-pred__half ex-pred__half--pos">
                            {side === 'pos' && (
                              <span className="ex-pred__bar ex-pred__bar--pos" data-on={s.ran || undefined} style={{ ['--m' as string]: Math.abs(v), ['--i' as string]: i }} />
                            )}
                          </span>
                        </div>
                      )
                    })}
                  </div>
                </section>
              </div>
            </Window>
            <span data-target="rest" className="ex-rest" />
          </>
        )}
      </Stage>
    </Figure>
  )
}
