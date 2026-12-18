import type { ModelMetadata } from '../../api/types'
import { fmt, modelLabel } from '../../lib/format'

export function ModelMeta({ name, meta }: { name: string; meta: ModelMetadata }) {
  const weights = Object.entries(meta.weights ?? {})
  const dropsXgboost = name === 'phase30' && meta.weights !== undefined && !('xgboost' in meta.weights)
  return (
    <div className="tile predict-meta">
      <div className="hstack">
        <b>{modelLabel(name)}</b>
        <span className="chip">Version {meta.version}</span>
      </div>
      <dl className="predict-kv">
        <dt>Kind</dt><dd>{meta.kind}</dd>
        <dt>Train n</dt><dd>{fmt(meta.n_train, 0)}</dd>
        <dt>Features</dt><dd>{fmt(meta.n_features, 0)}</dd>
      </dl>
      <details className="predict-details">
        <summary>Checksums</summary>
        <dl className="predict-kv">
          <dt>Fingerprint</dt><dd title={meta.fingerprint}>{meta.fingerprint.slice(0, 12)}</dd>
          <dt>Digest</dt><dd title={meta.digest}>{meta.digest ? meta.digest.slice(0, 12) : 'n/a'}</dd>
        </dl>
      </details>
      {weights.length > 0 && (
        <div className="hstack">
          {weights.map(([k, w]) => <span key={k} className="chip">{k} {fmt(w, 2)}</span>)}
        </div>
      )}
      {dropsXgboost && <p className="xs muted">XGBoost: zero weight, dropped</p>}
      {meta.correction && <p className="xs muted">Output correction: {meta.correction}</p>}
    </div>
  )
}
