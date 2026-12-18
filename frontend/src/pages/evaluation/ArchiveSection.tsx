import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import { useApp } from '../../state/app'
import { Empty, Loading, Notice } from '../../components/ui'
import { errMsg, fmtSigned } from '../../lib/format'
import { parseArchive, type Archive, type ArchiveRun } from './archive'
import { SectionHead } from './SectionHead'
import { ArchiveTable } from './ArchiveTable'
import { SplitsBlock } from './SplitsBlock'

// Checks run after the six-split policy choice. Listed so their outcome is stated, not hidden.
const LATER = new Set(['confirmation_777', 'grouped_2026', 'calibrated_grouped_2026'])

function laterSummary(later: ArchiveRun[]): { verdict: string; details: string } {
  const above = later.filter(r => r.gain > 0).length
  const verdict = above === 0
    ? 'Checks run after the policy was chosen (split 777 and the name-group stress tests) did not win: Selected was not above Random on ALC-AUC in any of them.'
    : `Checks run after the policy was chosen (split 777 and the name-group stress tests): Selected was above Random in ${above} of ${later.length}.`
  const details = later.map(r => `${r.source}, ${r.dataset} ${fmtSigned(r.gain, 4)}`).join(' · ')
  return { verdict, details }
}

export function ArchiveSection() {
  const { line } = useApp()
  const [archive, setArchive] = useState<Archive | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [both, setBoth] = useState(false)

  useEffect(() => {
    let alive = true
    api.benchmarks()
      .then(r => { if (alive) setArchive(parseArchive(r.sources)) })
      .catch(e => { if (alive) setError(errMsg(e)) })
    return () => { alive = false }
  }, [])

  const keep = (dataset: string) => both || dataset === line
  const runs = archive?.runs.filter(r => keep(r.dataset)) ?? []
  const splits = archive?.splits.filter(s => keep(s.dataset)) ?? []
  const later = runs.filter(r => LATER.has(r.sourceId))
  const laterInfo = later.length > 0 ? laterSummary(later) : null

  return (
    <section className="card eval-section" data-tour="eval-archive">
      <SectionHead
        chip="Archive"
        title="Archived benchmark runs"
        aside={
          <button type="button" className="btn btn-outline sm eval-toggle" aria-pressed={both} onClick={() => setBoth(v => !v)}>
            Show both lines
          </button>
        }
      />
      <p className="eval-sub">Stored results from this repository (outputs/live_demo). Not recomputed here.</p>
      {error && <Notice tone="bad">{error}</Notice>}
      {!archive && !error && <Loading label="Reading archived benchmark runs…" />}
      {archive && (
        <>
          {archive.skipped.length > 0 && (
            <Notice>Unreadable: {archive.skipped.length} archived {archive.skipped.length === 1 ? 'entry' : 'entries'} skipped ({archive.skipped.join(', ')}).</Notice>
          )}
          {runs.length === 0 ? <Empty title={`No archived runs for ${line}`} /> : <ArchiveTable runs={runs} />}
          {laterInfo && (
            <p className="xs">
              <b>{laterInfo.verdict}</b> <span className="muted">{laterInfo.details}</span>
            </p>
          )}
          {splits.length > 0 && <SplitsBlock splits={splits} />}
        </>
      )}
    </section>
  )
}
