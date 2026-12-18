import { Chip, Count, Fly, Stage, Window, type Act } from '../vendor/stageshow'
import { Figure } from './Figure'

// Acquisition, illustrated: the policy picks a batch of unlabelled dots in order;
// they fly into the Simulated Oracle and return as labelled dots in their slots.
// Shapes only. The counter is a generic delta, not a result.

const DOTS = 60
const LABELLED_AT_START = 20 // rows 0 and 1: the labelled cluster
const BATCH = [22, 24, 27, 31, 33, 36, 38, 42] // unlabelled dots, picked in this order

type S = {
  picked: number[]
  out: number[] // flying into the Oracle
  inside: number[] // inside the Oracle, hidden in the grid
  back: number[] // flying back out as labelled dots
  done: number[] // labelled by the batch
  added: number
  fade: boolean
}
const START: S = { picked: [], out: [], inside: [], back: [], done: [], added: 0, fade: false }

const isLabelled = (i: number, s: S) => i < LABELLED_AT_START || s.done.includes(i)
const isAway = (i: number, s: S) => s.out.includes(i) || s.inside.includes(i) || s.back.includes(i)

async function script(a: Act<S>) {
  await a.wait(700)
  for (const i of BATCH) {
    await a.set((s) => ({ picked: [...s.picked, i] }))
    await a.wait(160)
  }
  await a.wait(400)
  for (const i of BATCH) {
    await a.set((s) => ({ out: [...s.out, i] }))
    await a.wait(110)
  }
  await a.wait(700) // the last flight lands
  await a.set({ picked: [], out: [], inside: BATCH, added: 20 })
  await a.wait(900)
  for (const i of BATCH) {
    await a.set((s) => ({ inside: s.inside.filter((x) => x !== i), back: [...s.back, i] }))
    await a.wait(110)
  }
  await a.wait(800)
  await a.set({ back: [], inside: [], done: BATCH })
  await a.wait(2400)
  await a.set({ fade: true })
  await a.wait(500)
  await a.snap({ ...START, fade: true })
  await a.set({ fade: false })
  await a.wait(400)
}

export function AcquireDemo() {
  return (
    <Figure>
      <Stage<S>
        className="ex-acq"
        width={480}
        height={300}
        fill
        compact={{ below: 440, width: 358, height: 224 }}
        initial={START}
        poster={{ ...START, done: BATCH, added: 20 }}
        script={script}
        play="loop"
        theme="light"
        palette="mono"
        accent="#252525"
        fidelity="standard"
      >
        {(s, rect, layout) => (
          <>
            <Window className="ex-win ex-acq__win" data-layout={layout}>
              <div className="ex-acq__body">
                <div className="ex-acq__grid" data-fade={s.fade || undefined}>
                  {Array.from({ length: DOTS }, (_, i) => (
                    <span
                      key={i}
                      data-target={`dot-${i}`}
                      className="ex-acq__dot"
                      data-kind={isLabelled(i, s) ? 'labelled' : 'open'}
                      data-picked={s.picked.includes(i) || undefined}
                      data-away={isAway(i, s) || undefined}
                    />
                  ))}
                </div>
                <aside className="ex-acq__side">
                  <Chip>
                    <Count value={s.added} format={(n) => `+${n}`} />
                  </Chip>
                  <div className="ex-acq__oracle" data-active={s.out.length > 0 || s.back.length > 0 || undefined}>
                    <span className="ex-acq__mouth" data-target="mouth" />
                    <span className="ex-acq__name">Simulated Oracle</span>
                  </div>
                </aside>
              </div>
            </Window>

            {BATCH.map((i) => (
              <Fly key={`out-${i}`} from={rect(`dot-${i}`)} to={rect('mouth')} go={s.out.includes(i)}>
                <span className="ex-acq__dot" data-kind="labelled" />
              </Fly>
            ))}
            {BATCH.map((i) => (
              <Fly key={`back-${i}`} from={rect('mouth')} to={rect(`dot-${i}`)} go={s.back.includes(i)}>
                <span className="ex-acq__dot" data-kind="labelled" />
              </Fly>
            ))}
          </>
        )}
      </Stage>
    </Figure>
  )
}
