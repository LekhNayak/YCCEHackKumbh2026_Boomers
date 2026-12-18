import { useEffect, useId, useRef, useState, type ChangeEvent, type ReactNode } from 'react'
import { Download, Loader2, Pause, Play, RotateCcw, StepForward, Upload, type LucideIcon } from 'lucide-react'
import { api } from '../../api/client'
import type { AppConfig, CellLine, ReplayEntry, SimConfig } from '../../api/types'
import { CountUp } from '../../components/CountUp'
import { Card, Loading, ModeBadge, Notice, Segmented, Select, Stat, Unavailable } from '../../components/ui'
import { ensembleLabel, errMsg, modelLabel, policyLabel } from '../../lib/format'
import { useApp } from '../../state/app'
import { SPEEDS, useSim } from '../../state/sim'
import './CommandCenter.css'

type FormMode = 'live' | 'replay'
type Draft = Partial<Record<'model' | 'policy' | 'ensemble' | 'split_mode' | 'split_seed' | 'start_seed' | 'random', string>>

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

/** Whole number in 0..max, or null. */
function parseSeed(text: string, max: number): number | null {
  const t = text.trim()
  if (!/^\d+$/.test(t)) return null
  const n = Number(t)
  return n <= max ? n : null
}

function parseSeedList(text: string, max: number): { seeds: number[]; error: string | null } {
  const parts = text.split(',').map(s => s.trim()).filter(s => s !== '')
  if (parts.length === 0) return { seeds: [], error: 'Enter at least one seed.' }
  const parsed = parts.map(p => parseSeed(p, max))
  if (parsed.some(n => n === null)) return { seeds: [], error: `Seeds are whole numbers from 0 to ${max}.` }
  const seeds = parsed.filter((n): n is number => n !== null)
  if (new Set(seeds).size !== seeds.length) return { seeds: [], error: 'Seeds must be distinct.' }
  return { seeds, error: null }
}

export function CommandCenter() {
  const { config, configError } = useApp()
  const { error, clearError } = useSim()
  if (!config) {
    return (
      <Card tour="command-center" title="Command center" className="cc">
        {configError ? <Unavailable what="Simulation controls" /> : <Loading label="Loading configuration…" />}
      </Card>
    )
  }
  return (
    <Card tour="command-center" title="Command center" className="cc">
      {error && (
        <Notice tone="bad">
          <span className="cc-notice">
            {error}
            <button type="button" className="btn btn-ghost sm" onClick={clearError} aria-label="Dismiss error">Dismiss</button>
          </span>
        </Notice>
      )}
      <Console config={config} />
    </Card>
  )
}

function Console({ config }: { config: AppConfig }) {
  const { line } = useApp()
  const { mode, working, initialize } = useSim()
  const d = config.defaults
  const [dataset, setDataset] = useState<CellLine>(line)
  const [formMode, setFormMode] = useState<FormMode>('live')
  const [draft, setDraft] = useState<Draft>({})
  const [detailsOpen, setDetailsOpen] = useState(false)
  useEffect(() => { if (mode === 'idle') setDataset(line) }, [line, mode])

  const pick = (k: keyof Draft, fallback: string) => draft[k] ?? fallback
  const patch = (k: keyof Draft, v: string) => setDraft(p => ({ ...p, [k]: v }))
  const model = pick('model', d.model)
  const policy = pick('policy', d.policy)
  const ensemble = pick('ensemble', d.ensemble)
  const splitMode = pick('split_mode', d.split_mode)
  const splitText = pick('split_seed', String(d.split_seed))
  const startText = pick('start_seed', String(d.start_seed))
  const randomText = pick('random', d.random_seeds.join(', '))

  const max = config.seed_max
  const splitSeed = parseSeed(splitText, max)
  const startSeed = parseSeed(startText, max)
  const random = parseSeedList(randomText, max)
  const seedInvalid = splitSeed === null || startSeed === null
  const detailsShown = detailsOpen || seedInvalid
  const dataMissing = config.data_files[dataset] === false
  const seedMsg = `Whole number from 0 to ${max}.`

  const payload: Partial<SimConfig> | null = splitSeed !== null && startSeed !== null && random.error === null
    ? { dataset, model, policy, ensemble, split_mode: splitMode, split_seed: splitSeed, start_seed: startSeed, random_seeds: random.seeds }
    : null
  const initReason = dataMissing ? `The ${dataset} data file is missing on the backend`
    : payload === null ? 'Fix the highlighted fields first'
    : working ? 'The server is busy'
    : null
  const fixed = config.fixed
  const phase30Help = `Phase 3.0 refits live on the ${fixed.initial} initial labels; it does not load the Stage 1 checkpoint`
  const source: FormMode = mode === 'replay' ? 'replay' : 'live'

  return (
    <>
      <div className="cc-form">
        <Field label="Dataset">
          <Segmented value={dataset} onChange={setDataset} name="cc-dataset" options={config.datasets.map(ds => ({ value: ds, label: ds }))} />
        </Field>
        <Field label="Mode">
          <Segmented value={formMode} onChange={setFormMode} name="cc-mode" options={[{ value: 'live', label: 'Live' }, { value: 'replay', label: 'Replay' }]} />
        </Field>
        <Select label="Model" value={model} onChange={e => patch('model', e.target.value)} help={model === 'phase30' ? phase30Help : undefined}>
          {config.models.map(m => <option key={m} value={m}>{modelLabel(m)}</option>)}
        </Select>
        <Select label="Acquisition policy" value={policy} onChange={e => patch('policy', e.target.value)}>
          {config.policies.map(p => <option key={p} value={p}>{policyLabel(p)}</option>)}
        </Select>
        <SeedInput label="Random acquisition seeds" value={randomText} onChange={v => patch('random', v)} error={random.error}
          title={`Comma separated whole numbers, 0 to ${max}, distinct`} />
        {detailsShown && (
          <>
            <Select label="Ensemble" value={ensemble} disabled={model !== 'phase30'} onChange={e => patch('ensemble', e.target.value)}
              help={model === 'phase30' ? undefined : 'Ensembles apply to Phase 3.0 only.'}>
              {config.ensembles.map(e => <option key={e} value={e}>{ensembleLabel(e)}</option>)}
            </Select>
            <Select label="Split mode" value={splitMode} onChange={e => patch('split_mode', e.target.value)}
              title="grouped holds out whole target-name groups: a harder stress test">
              {config.split_modes.map(s => <option key={s} value={s}>{cap(s)}</option>)}
            </Select>
            <SeedInput label="Split seed" value={splitText} onChange={v => patch('split_seed', v)} error={splitSeed === null ? seedMsg : null} />
            <SeedInput label="Start seed" value={startText} onChange={v => patch('start_seed', v)} error={startSeed === null ? seedMsg : null} />
          </>
        )}
      </div>

      <div className="cc-row">
        <div className="cc-protocol">
          <span className="label-micro">Fixed protocol</span>
          <span className="chip">{fixed.initial} initial labels</span>
          <span className="chip">{fixed.rounds} rounds</span>
          <span className="chip">{fixed.batch} queries per round</span>
          <span className="chip">{fixed.initial + fixed.batch * fixed.rounds} final budget</span>
        </div>
        <button type="button" className="btn btn-ghost sm cc-toggle" aria-expanded={detailsShown} disabled={seedInvalid}
          title={seedInvalid ? 'Fix the seed fields first' : undefined} onClick={() => setDetailsOpen(o => !o)}>
          {detailsShown ? 'Hide details' : 'Show details'}
        </button>
      </div>

      {formMode === 'live' ? (
        <>
          {dataMissing && (
            <Notice tone="warn">
              The {dataset} dataset file (data_files.{dataset}) is not present on the backend, so Initialize is disabled. Replay mode still works.
            </Notice>
          )}
          <div className="cc-actions">
            <ActionButton variant="primary" reason={initReason} onClick={() => { if (payload) void initialize(payload) }}>
              {mode === 'idle' ? 'Initialize' : 'Re-initialize'}
            </ActionButton>
            {working && <span className="cc-working xs muted" role="status"><Loader2 size={14} className="spin" />{working}</span>}
            <Transport replay={false} />
          </div>
        </>
      ) : (
        <>
          <ReplayPicker />
          <div className="cc-actions"><Transport replay /></div>
        </>
      )}

      <StatusStrip config={config} source={source} preview={{
        policy, model, splitSeed, startSeed, arms: random.error ? null : random.seeds.length,
      }} />
    </>
  )
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="cc-field" role="group" aria-label={label}>
      <span className="label-micro label">{label}</span>
      {children}
    </div>
  )
}

function SeedInput({ label, value, onChange, error, title }:
  { label: string; value: string; onChange: (v: string) => void; error: string | null; title?: string }) {
  const id = useId()
  const errId = `${id}-err`
  return (
    <div className="cc-field">
      <label htmlFor={id} className="label-micro label">{label}</label>
      <input id={id} className="field" inputMode="numeric" autoComplete="off" value={value} title={title}
        aria-invalid={error !== null} aria-describedby={error ? errId : undefined} onChange={e => onChange(e.target.value)} />
      {error && <p id={errId} className="cc-error">{error}</p>}
    </div>
  )
}

function ActionButton({ reason, onClick, icon: Icon, variant = 'outline', children }:
  { reason: string | null; onClick: () => void; icon?: LucideIcon; variant?: 'primary' | 'outline' | 'ghost'; children: ReactNode }) {
  return (
    <button type="button" className={`btn btn-${variant}`} disabled={reason !== null} title={reason ?? undefined} onClick={onClick}>
      {Icon && <Icon size={14} />}
      {children}
    </button>
  )
}

/** Playback controls shared by live runs and replays. Every disabled state carries its reason in `title`. */
function Transport({ replay }: { replay: boolean }) {
  const { mode, state, shown, total, stage, playing, speed, setSpeed, working, play, pause, next, reset, exportResults, revealAll } = useSim()
  const idle = mode === 'idle'
  const busy = working !== null
  const ceiling = mode === 'replay' ? (state?.status.round ?? 0) : total
  const done = shown >= ceiling
  const busyReason = busy ? 'The server is busy' : null
  const stepReason = stage !== 'idle' ? 'A round is in progress' : done ? 'All rounds are shown' : null

  const playReason = playing ? null : idle ? 'Initialize a run first' : (busyReason ?? stepReason)
  const playLabel = playing ? 'Pause' : replay ? 'Play' : shown === 0 ? 'Start' : 'Resume'
  const nextReason = idle ? 'Initialize a run first' : (busyReason ?? stepReason)
  const revealReason = mode !== 'replay' ? 'Load a replay first' : (busyReason ?? (done ? 'All rounds are shown' : null))
  const resetReason = idle ? 'No run to reset' : busyReason
  const exportReason = idle ? 'Initialize a run to export results' : busyReason

  return (
    <>
      <ActionButton reason={playReason} icon={playing ? Pause : Play} onClick={() => { if (playing) pause(); else play() }}>
        {playLabel}
      </ActionButton>
      <ActionButton reason={nextReason} icon={StepForward} onClick={() => void next()}>Next round</ActionButton>
      {replay && <ActionButton reason={revealReason} onClick={revealAll}>Show all rounds</ActionButton>}
      <ActionButton reason={resetReason} icon={RotateCcw} onClick={() => void reset()}>Reset</ActionButton>
      <ActionButton reason={exportReason} icon={Download} onClick={() => void exportResults()}>Export results</ActionButton>
      <div className="cc-speed" role="group" aria-label="Playback speed">
        <span className="label-micro">Speed</span>
        <Segmented value={speed} onChange={setSpeed} name="cc-speed" options={SPEEDS.map(s => ({ value: s, label: `${s}x` }))} />
      </div>
    </>
  )
}

function ReplayPicker() {
  const { working, loadReplay, uploadReplay } = useSim()
  const [entries, setEntries] = useState<ReplayEntry[] | null>(null)
  const [choice, setChoice] = useState('')
  const [verify, setVerify] = useState(false)
  const [listError, setListError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    let alive = true
    api.replays()
      .then(r => { if (alive) { setEntries(r.replays); setChoice(r.replays[0]?.id ?? '') } })
      .catch(e => { if (alive) setListError(errMsg(e)) })
    return () => { alive = false }
  }, [])

  const busy = working !== null
  const loadReason = busy ? 'The server is busy' : choice === '' ? 'Select a stored replay first' : null
  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (file) void uploadReplay(file, verify)
  }

  return (
    <div className="cc-replay">
      <div className="cc-actions">
        <div className="cc-grow">
          <Select label="Stored replay" value={choice} onChange={e => setChoice(e.target.value)} disabled={!entries?.length}>
            {entries === null ? <option value="">Loading replays…</option>
              : entries.length === 0 ? <option value="">No stored replays</option>
              : entries.map(r => <option key={r.id} value={r.id}>{`${r.label} · ${r.size_mb} MB`}</option>)}
          </Select>
        </div>
        <ActionButton variant="primary" reason={loadReason} onClick={() => void loadReplay(choice, verify)}>Load replay</ActionButton>
        <ActionButton reason={busy ? 'The server is busy' : null} icon={Upload} onClick={() => fileRef.current?.click()}>
          Upload replay file
        </ActionButton>
        <input ref={fileRef} type="file" accept=".json,application/json" hidden onChange={onFile} />
      </div>
      <label className="cc-check">
        <input type="checkbox" checked={verify} onChange={e => setVerify(e.target.checked)} />
        Also verify against the dataset (slower)
      </label>
      {listError && <Notice tone="bad">Replay list unavailable: {listError}</Notice>}
    </div>
  )
}

interface Preview { policy: string; model: string; splitSeed: number | null; startSeed: number | null; arms: number | null }

/** Six tiles. Before a run they show the form selection, run-derived values show a dash. */
function StatusStrip({ config, source, preview }: { config: AppConfig; source: FormMode; preview: Preview }) {
  const { mode, state, shown, total } = useSim()
  const { fixed } = config
  const active = mode !== 'idle'
  const run = active ? state : null
  const policy = run?.config?.policy ?? preview.policy
  const model = run?.config?.model ?? preview.model
  const split = run ? (run.config?.split_seed ?? null) : preview.splitSeed
  const start = run ? (run.config?.start_seed ?? null) : preview.startSeed
  const arms = run ? (run.random_arms ?? []).filter(a => a.startsWith('random:')).length : preview.arms
  const acquired = fixed.batch * shown
  const endBudget = fixed.initial + fixed.batch * fixed.rounds

  return (
    <div className="cc-status-block">
      <div className="cc-status">
        <Stat label="Mode" value={<ModeBadge size="sm" />} sub={mode === 'replay' ? (state?.replay_source ?? undefined) : undefined} />
        <Stat label="Round" value={active ? <CountUp value={shown} suffix={` / ${total}`} /> : '—'} />
        <Stat label="Labelled budget" value={active ? <CountUp value={fixed.initial + acquired} /> : '—'}
          sub={`${fixed.initial} → ${endBudget}`} />
        <Stat label="Acquired targets" value={active ? <CountUp value={acquired} /> : '—'} sub={`of ${fixed.batch * fixed.rounds}`} />
        <Stat label="Policy" value={<span className="cc-stat-text">{policyLabel(policy)}</span>} sub={modelLabel(model)} />
        <Stat label="Seeds" value={<span className="cc-stat-text">{`${split ?? '—'} / ${start ?? '—'}`}</span>}
          sub={arms === null ? 'split / start' : `${arms} Random arm${arms === 1 ? '' : 's'}`} />
      </div>
      <div className="cc-progress" aria-hidden="true">
        <span style={{ width: `${active && total > 0 ? (shown / total) * 100 : 0}%` }} />
      </div>
      <div className="cc-foot">
        <p className="xs muted" aria-live="polite">{active ? `Round ${shown} of ${total}` : 'No run yet'}</p>
        <p className="cc-source xs">
          <span className={`chip ${source === 'live' ? 'dark' : 'warn'}`}>{source === 'live' ? 'LIVE' : 'REPLAY'}</span>
          <span className="muted">{source === 'live' ? 'computed now on this machine' : 'stored file, nothing is recomputed'}</span>
        </p>
      </div>
    </div>
  )
}
