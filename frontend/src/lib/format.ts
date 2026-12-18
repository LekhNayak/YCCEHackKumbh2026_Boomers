import type { Metric } from '../api/types'

/** Null from the services means "not defined", never zero. */
export const fmt = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined || !Number.isFinite(v) ? 'n/a' : v.toFixed(d)
export const fmtSigned = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined || !Number.isFinite(v) ? 'n/a' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d)
export const fmtSci = (v: number) => (Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(1) : v.toFixed(3))

export interface MetricMeta { key: Metric; label: string; short: string; higherIsBetter: boolean; proxy: boolean; note: string }
export const METRICS: MetricMeta[] = [
  { key: 'pds', label: 'PDS (cosine)', short: 'PDS', higherIsBetter: true, proxy: false, note: 'Perturbation discrimination score, cell-eval2 compatible. 0.5 is chance, 1.0 is perfect.' },
  { key: 'mae', label: 'MAE', short: 'MAE', higherIsBetter: false, proxy: false, note: 'Mean absolute error of the predicted shift over the held-out panel. Lower is better.' },
  { key: 'des_surrogate', label: 'DES surrogate', short: 'DES (proxy)', higherIsBetter: true, proxy: true, note: 'Sign-agreement proxy at observed significant genes. Not the official DES.' },
  { key: 'delta_pearson_degs', label: 'Δ Pearson on DEGs', short: 'Δ Pearson (proxy)', higherIsBetter: true, proxy: true, note: 'Pearson of predicted vs observed shift at significant genes, using a pseudobulk control-null call. A proxy.' },
]
export const metricMeta = (k: Metric) => METRICS.find(m => m.key === k)!

const POLICY: Record<string, string> = {
  random: 'Random', uncertainty: 'Uncertainty', diversity: 'Diversity', combined: 'Combined', coverage: 'Coverage',
  variance_reduction: 'Variance reduction', hybrid: 'Hybrid', calibrated_combined: 'Calibrated Combined', calibrated_hybrid: 'Calibrated Hybrid',
}
export const policyLabel = (p: string) => POLICY[p] ?? p
const MODEL: Record<string, string> = { phase30: 'Phase 3.0 (live refit)', phase26: 'Phase 2.6', phase27: 'Phase 2.7', mlp: 'Residual MLP', kernel: 'Kernel Ridge', xgboost: 'XGBoost', mean: 'Perturbation-Mean', ridge: 'Ridge-Linear', ensemble: 'Ensemble', vcnext: 'Paired-Screen Transfer' }
export const modelLabel = (m: string) => MODEL[m] ?? m
export const ensembleLabel = (e: string) => e.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase())

export function armLabel(arm: string, policy?: string) {
  if (arm === 'selected') return policy ? policyLabel(policy) : 'Selected policy'
  if (arm.startsWith('random:')) return `Random · seed ${arm.slice(7)}`
  if (arm === 'ridge') return 'Ridge-Linear'
  if (arm === 'mean') return 'Perturbation-Mean'
  return arm
}

export const REASON: Record<string, string> = {
  'uniform exploration': 'Exploration',
}
export const isExploration = (reason: string) => reason === 'uniform exploration' || reason === 'uniform random sample'

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

export function errMsg(e: unknown) { return e instanceof Error ? e.message : String(e) }
