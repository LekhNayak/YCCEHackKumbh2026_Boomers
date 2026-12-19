import { useEffect, useState } from 'react'

// One set of cost assumptions for every page that quotes money, so Overview and Evaluation always agree.
// $30 is the published lower-bound estimate for one perturbation (Huang et al. 2023, bioRxiv 10.1101/2023.12.12.571389);
// a lab's own quote should replace it.
export const DEFAULT_RATE = '30'
export const DEFAULT_VALIDATE = '10'

function stored(key: string, fallback: string) {
  try { return localStorage.getItem(key) ?? fallback } catch { return fallback }
}

export function useCostAssumptions() {
  const [rate, setRate] = useState(() => stored('vc-cost-rate', DEFAULT_RATE))
  const [validate, setValidate] = useState(() => stored('vc-validate-pct', DEFAULT_VALIDATE))
  useEffect(() => {
    try { localStorage.setItem('vc-cost-rate', rate); localStorage.setItem('vc-validate-pct', validate) } catch { /* private mode */ }
  }, [rate, validate])
  const parsedRate = rate.trim() === '' ? NaN : Number(rate)
  return {
    rate, setRate, validate, setValidate,
    /** Null when the field is blank or invalid, so no dollar figure is invented. */
    rateValue: Number.isFinite(parsedRate) && parsedRate >= 0 ? parsedRate : null,
    validatePct: validate.trim() === '' ? 0 : Number(validate),
  }
}
