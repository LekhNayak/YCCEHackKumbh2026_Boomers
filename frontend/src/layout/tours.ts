// Every target is an element carrying data-tour="<id>". Keep copy to one short sentence each.
export interface TourStep { target: string; title: string; body: string; side?: 'right' | 'left' | 'top' | 'bottom' }
export interface PageTour { route: string; name: string; steps: TourStep[] }

export const TOURS: PageTour[] = [
  { route: '/app/overview', name: 'Overview', steps: [
    { target: 'nav', title: 'Five pages, one story', body: 'Overview, Prediction, the Active Learning Lab, Uncertainty and Evaluation. The Lab is the centerpiece.', side: 'right' },
    { target: 'line-switch', title: 'Cell line', body: 'Switch between K562 and RPE1. The choice follows you across every page.', side: 'bottom' },
    { target: 'mode-badge', title: 'Run mode', body: 'IDLE, LIVE (computed now) or REPLAY (a stored file). Replay is never shown as live.', side: 'bottom' },
    { target: 'status-strip', title: 'Live status', body: 'Model, policy, round and label budget at a glance.', side: 'bottom' },
    { target: 'impact', title: 'Why it matters', body: 'A savings scenario you control, beside what we have really measured.', side: 'top' },
    { target: 'results-summary', title: 'Results, kept separate', body: 'Stage 1 and Stage 2 use different models and partitions, so their numbers are never mixed.', side: 'top' },
    { target: 'architecture', title: 'How the system fits together', body: 'Stage 1 predicts with a frozen model. Stage 2 learns which experiments to ask for next. They are independent.', side: 'top' },
  ] },
  { route: '/app/predict', name: 'Prediction Explorer', steps: [
    { target: 'predict-controls', title: 'Pick a model and a target', body: 'Only held-out development targets can be queried. Inference is index-based.', side: 'right' },
    { target: 'shift-chart', title: 'Predicted expression shift', body: 'The largest predicted changes against non-targeting controls. These are ranked effects, not significance calls.', side: 'left' },
    { target: 'ensemble-card', title: 'Ensemble decomposition', body: 'How the residual MLP and Kernel Ridge members combine into the final prediction.', side: 'left' },
    { target: 'target-detail', title: 'Target detail', body: 'Identity, model version and the estimated error for this target.', side: 'top' },
  ] },
  { route: '/app/lab', name: 'Active Learning Lab', steps: [
    { target: 'command-center', title: 'Command center', body: 'Choose a setup, then Initialize. The budget is fixed: 300 labels, 10 rounds of 20.', side: 'bottom' },
    { target: 'partition-map', title: 'What the learner knows', body: 'Every dot is a target: labelled, still unlabelled, newly acquired, or held out for evaluation.', side: 'left' },
    { target: 'pipeline', title: 'One round, step by step', body: 'Evaluate candidates, apply the policy, pick 20, query the Simulated Oracle, refit, score.', side: 'bottom' },
    { target: 'round-timeline', title: 'Ten rounds', body: 'Click any finished round to inspect it.', side: 'top' },
    { target: 'batch-cards', title: 'The acquired batch', body: 'The 20 targets in the order they were chosen, with the pre-query reason for each.', side: 'top' },
    { target: 'oracle', title: 'Simulated Oracle', body: 'Reveals archived labels for the chosen targets. Nothing is run in a wet lab.', side: 'left' },
    { target: 'learning-curves', title: 'Learning curves', body: 'Selected policy against Random, Ridge-Linear and Mean. Switch metrics; directions differ.', side: 'top' },
    { target: 'round-details', title: 'Why this batch?', body: 'Scores before and after, the gap to Random, and the diagnostics recorded before the reveal.', side: 'top' },
  ] },
  { route: '/app/uncertainty', name: 'Uncertainty Analysis', steps: [
    { target: 'unc-stage1', title: 'Stage 1 signals', body: 'Estimated absolute error and its raw ingredients. They sit on different scales and are never averaged.', side: 'right' },
    { target: 'unc-stage2', title: 'Stage 2 calibration', body: 'How well uncertainty ranks real held-out error, by round.', side: 'left' },
    { target: 'unc-caveat', title: 'An advisory signal', body: 'Not a probability and not a reliability score. The correlation is modest.', side: 'top' },
  ] },
  { route: '/app/evaluation', name: 'Evaluation & Comparison', steps: [
    { target: 'eval-stage1', title: 'Stage 1 scores', body: 'The frozen model against Perturbation-Mean and Ridge-Linear on held-out development targets.', side: 'bottom' },
    { target: 'eval-stage2', title: 'Stage 2 comparison', body: 'ALC-AUC over rounds 1 to 10, including where the policy did not win.', side: 'top' },
    { target: 'eval-archive', title: 'Archived benchmarks', body: 'Earlier runs from the repository, negative results included.', side: 'top' },
  ] },
]
export const GLOBAL_STEPS: TourStep[] = [
  { target: 'chat-button', title: 'Assistant', body: 'A conversation space for questions about the data. The backend for it is not connected yet.', side: 'bottom' },
]
