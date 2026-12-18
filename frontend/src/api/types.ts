// Mirrors backend/adapter.py. Nullable numbers are real nulls from the services: show "n/a", never 0.
export type CellLine = 'K562' | 'RPE1'
export type Metric = 'pds' | 'mae' | 'des_surrogate' | 'delta_pearson_degs'
export type Mode = 'idle' | 'live' | 'replay'

export interface ModelEntry { name: string; cell_line: string; kind: string; version: string }

export interface AppConfig {
  datasets: CellLine[]
  policies: string[]
  models: string[]
  ensembles: string[]
  split_modes: string[]
  fixed: { initial: number; batch: number; rounds: number }
  defaults: SimConfig & Record<string, unknown>
  prediction_models: Record<string, ModelEntry[]>
  /** Per line, the best Stage 1 model whose files are present. Ranked server-side. */
  recommended_model: Record<string, string>
  data_files: Record<string, boolean>
  checkpoints: Record<string, boolean>
  seed_max: number
}

export interface SimConfig {
  dataset: CellLine
  model: string
  policy: string
  ensemble: string
  split_mode: string
  split_seed: number
  start_seed: number
  random_seeds: number[]
}

// ---- Stage 1 ----------------------------------------------------------------
export interface ModelMetadata {
  name: string; version: string; kind: string; cell_line: string; fingerprint: string
  n_features: number; n_train: number; uncertainty: string
  path?: string; digest?: string
  weights?: Record<string, number>; correction?: string
  // Paired-screen transfer models carry a donor screen and an amplitude gain, and their
  // members are an additive decomposition rather than a mixture.
  donor?: string; targets_with_donor?: number; shared_panel_genes?: number
  deviation_gain?: number; members_are?: string
}
export interface PredictionState { loaded: boolean; line?: CellLine; name?: string; metadata?: ModelMetadata; busy?: Busy | null }
export interface DevTarget { index: number; key: string; symbol: string }
export interface Shift { feature_index: number; gene_id: string; symbol: string; delta: number; is_self: boolean }
export interface MemberResult { values: number[]; l2: number; mean_abs: number; cosine_to_final: number | null }
export interface PredictionRun {
  target: DevTarget
  cell_line: CellLine
  model: string
  version: string
  metadata: ModelMetadata
  weights?: Record<string, number>
  correction?: string
  n_features: number
  shifts: Shift[]                 // top 100 by |delta|, signed
  final: { l2: number; mean_abs: number }
  final_values: number[]          // aligned with shifts
  members: Record<string, MemberResult>   // values aligned with shifts
  members_unavailable_reason: string | null
  estimated_error_available: boolean
  status: string
}
export interface SignalStat { value: number; percentile: number | null; min: number; median: number; max: number; quantiles: number[] }
export interface Stage1Uncertainty {
  index: number; model: string; uncertainty_kind: string
  estimated_absolute_error: SignalStat | null
  signals: Record<string, SignalStat>
  population_size: number; position: number
}
export interface ScoreSet {
  mae: number; pds_cosine: number; pds_l1: number; des_overlap_proxy: number; des_offtarget_proxy: number
  direction_at_de_proxy: number | null; delta_pearson_degs_proxy: number | null
  n_targets: number; dispersion_ratio: number
  [k: string]: number | null
}
export interface Stage1Evaluation {
  cell_line: CellLine; partition: string; model: string; n: number; seconds?: number
  scores: { full: ScoreSet; mean: ScoreSet; ridge: ScoreSet }
}

// ---- Stage 2 ----------------------------------------------------------------
export type ScoreRow = Record<Metric, number | null>
export type Curves = Record<string, ScoreRow[]>
export interface Busy { op: string; since: number }
export interface SimStatus {
  mode: Mode; dataset?: CellLine; round: number; labelled?: number; complete: boolean
  failed?: boolean; latest_pds?: Record<string, number | null>; partition_verified?: boolean
}
export interface MetricSummary {
  curves: Record<string, number[]>
  random_mean_curve: number[]
  random_sd_curve: (number | null)[]
  alc_auc: Record<string, number>
  random_auc_mean: number | null
  random_auc_sd: number | null
  pds_gain_auc_absolute?: number | null
  pds_gain_auc_relative?: number | null
  final?: Record<string, number>
  average_rounds_1_10?: Record<string, number>
}
export interface Comparison {
  n_rounds: number; complete: boolean
  metrics: Partial<Record<Metric, MetricSummary>>
  pds_gain_auc_absolute?: number | null; pds_gain_auc_relative?: number | null
  random_auc_mean?: number | null; random_auc_sd?: number | null
}
export interface RoundSummary {
  round: number; labelled: number; new: number; indices: number[]
  diagnostics: Record<string, string | number | boolean | null>
}
export interface Partition {
  dataset: CellLine; total: number; protected_final: number; reserved_other: number
  initial: number[]; pool: number[]; evaluation: number[]
}
export interface SimState {
  status: SimStatus
  config?: SimConfig & Record<string, unknown>
  settings?: Record<string, unknown>
  fingerprint?: string
  curves?: Curves
  comparison?: Comparison
  rounds?: RoundSummary[]
  partition?: Partition
  replay_source?: string | null
  random_arms?: string[]
  fixed?: { initial: number; batch: number; rounds: number }
  busy: Busy | null
  error: { op: string; message: string; type: string } | null
}
export interface BatchTarget {
  index: number; symbol?: string; key?: string; position: number; reason: string
  mlp_sd?: number | null; family_gap?: number | null; estimated_mae?: number | null
  marginal_gain?: number | null; priority_weight?: number | null
}
export interface OracleAudit {
  rounds_completed: number; labels_revealed: number; batch_size: number; total_budget: number
  all_batches_exact_size: boolean; no_duplicate_labels: boolean; all_within_pool: boolean; budget_respected: boolean
}
export interface RoundDetail {
  round: number; policy: string; batch: BatchTarget[]; labelled: number; newly_labelled: number
  diagnostics: Record<string, string | number | boolean | null>
  scores: {
    before: ScoreRow; after: ScoreRow; random_before: ScoreRow; random_after: ScoreRow
    selected_minus_random: ScoreRow; n_random_arms: number
  }
  oracle: OracleAudit | null
}
export interface UncertaintyBlock {
  spearman: number | null
  calibration_bins: { n: number; mean_uncertainty: number; mean_actual_mae: number; quantile_error: number | null }[]
  scatter: { index?: number; uncertainty: number; actual_mae: number }[]
}
export interface SimUncertainty {
  arm: string; round: number
  uncertainty: { raw?: UncertaintyBlock; calibrated?: UncertaintyBlock }
  metadata: Record<string, string>
}
export interface ReplayEntry { id: string; label: string; size_mb: number }
export interface BenchmarkSource { id: string; path: string; data: unknown }
