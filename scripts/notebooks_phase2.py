"""Phase 2 notebook definitions (05-09), imported by make_notebooks.py.

Kept in its own module so the Phase 1 generator stays untouched and so these cell bodies
can use triple-quoted source without nesting inside another triple-quoted string.
"""

from __future__ import annotations

PHASE2_SETUP = '''\
import numpy as np, json, time
from virtualcell import acquisition as A, ensemble as E, features as F, metrics as M
from virtualcell.splits import training_view
from virtualcell.data import load_perturbation_data
from virtualcell.oracle import VirtualOracle, OracleViolation
from virtualcell.splits import make_active_learning_split, make_target_splits
from virtualcell.train import TrainConfig, detect_device

CELL_LINE = "K562"
SPLIT_SEED = 20261218              # decides partition membership only
MODEL_SEEDS = (20261218, 7, 101)   # decide initialisation only -- separated, item 3
N_COMPONENTS = 32

data_dir = find_data_dir(required=(CELL_LINE,))
d = load_perturbation_data(os.path.join(data_dir, DATA_FILES[CELL_LINE]), CELL_LINE, fixed_panel=True)
splits = make_target_splits(d.target_key, split_seed=SPLIT_SEED)
tcol = d.target_col
device, env = detect_device()

print("partitions:", {k: len(splits[f"{k}_idx"]) for k in splits["partitions"]})
print("'final' is RESERVED -- it is not read in notebooks 05-09")
print("device:", device)
out_dir = os.path.join(OUT_ROOT, "phase2_corrected", CELL_LINE)
os.makedirs(out_dir, exist_ok=True)
'''

ENSEMBLE_CELL = '''\
al = make_active_learning_split(splits, n_initial=300, split_seed=SPLIT_SEED)
visible = training_view(d.delta, al["initial_idx"], splits["val_idx"])
fs, feats = F.build_features(visible, tcol, al["initial_idx"], d.gene_stats, N_COMPONENTS)

cfg = TrainConfig(seed=0, n_components=N_COMPONENTS, select_on="pds",
                  max_epochs=400, patience=40)
t0 = time.time()
ens = E.train_deep_ensemble(feats, visible, tcol, al["initial_idx"], splits["val_idx"],
                            fs.basis, fs.mean_profile, cfg, model_seeds=MODEL_SEEDS,
                            device=device, verbose=True)
print(f"3 members trained on {len(al['initial_idx'])} targets in {time.time()-t0:.1f}s")
print("members differ only in model_seed; training targets are identical (item 7)")
'''

CALIB_CELL = '''\
calib_idx = splits["calib_idx"]
member_preds = ens.predict(feats[calib_idx], tcol[calib_idx], device=device)
mean_pred = member_preds.mean(axis=0)

unc = E.per_target_uncertainty(member_preds, d.control_delta)
err = E.per_target_error(mean_pred, d.delta[calib_idx], tcol[calib_idx])
effect = np.linalg.norm(d.delta[calib_idx], axis=1)

reports = {}
for key in ("raw", "noise_adjusted"):
    rep = E.calibration_report(unc[key], err, effect)
    reports[key] = rep
    print(f"\\n--- uncertainty: {key} ---")
    print(f"  Spearman vs MAE           {rep['spearman_mae']:+.4f}")
    print(f"  Spearman vs (1 - PDS)     {rep['spearman_one_minus_pds']:+.4f}")
    print(f"  Spearman vs effect size   {rep['spearman_uncertainty_vs_effect_size']:+.4f}")
    for band, v in rep["stratified_by_effect_size"].items():
        print(f"  within {band} (n={v['n']:3d})  "
              f"rho_mae={v.get('spearman_mae', float('nan')):+.4f}")
'''

DIAGNOSTIC_CELL = '''\
# Item 7 fixes the training targets, so the bagged ensemble below is NOT what we report.
# It tests one hypothesis: that init-only members of a small, heavily-regularised,
# residual-on-mean model converge to near-identical solutions, leaving disagreement too
# small to track error. Evidence, not assertion.
bag = E.train_bagged_ensemble(feats, visible, tcol, al["initial_idx"], splits["val_idx"],
                              fs.basis, fs.mean_profile, cfg, MODEL_SEEDS,
                              bag_fraction=0.8, device=device, verbose=False)
bag_preds = bag.predict(feats[calib_idx], tcol[calib_idx], device=device)
mc = E.mc_dropout_predictions(ens.members[0], feats[calib_idx], tcol[calib_idx],
                              n_passes=30, device=device)

print("mean across-member SD (higher = more member diversity):")
print(f"  init-only ensemble  {member_preds.std(0, ddof=1).mean():.5f}")
print(f"  bagged ensemble     {bag_preds.std(0, ddof=1).mean():.5f}")
print(f"  MC dropout          {mc.std(0, ddof=1).mean():.5f}")
print(f"  measurement noise   {unc['noise_floor_mean']:.5f}   <- the floor to beat")

for nm, mp in (("bagged", bag_preds), ("mc_dropout", mc)):
    u = E.per_target_uncertainty(mp, d.control_delta)["raw"]
    e = E.per_target_error(mp.mean(0), d.delta[calib_idx], tcol[calib_idx])
    print(f"{nm:11s} Spearman(unc, MAE) = "
          f"{E.calibration_report(u, e)['spearman_mae']:+.4f}")
'''

ENS_VS_SINGLE_CELL = '''\
sig = M.significant_gene_mask(d.delta[calib_idx], d.control_delta)
one = ens.members[0].predict_numpy(feats[calib_idx], tcol[calib_idx], device=device)
for nm, p in (("single member", one), ("ensemble mean", mean_pred)):
    r = M.evaluate(p, d.delta[calib_idx], tcol[calib_idx], sig)
    print(f"{nm:15s} PDS={r['pds_cosine']:.4f}  MAE={r['mae']:.4f}  "
          f"disp={r['dispersion_ratio']:.3f}")

with open(os.path.join(out_dir, "uncertainty_calibration.json"), "w") as fh:
    json.dump({"calibration": reports, "model_seeds": list(MODEL_SEEDS),
               "n_initial_targets": int(len(al["initial_idx"])),
               "split_seed": SPLIT_SEED}, fh, indent=2, default=str)
np.savez_compressed(os.path.join(out_dir, "uncertainty_calib.npz"),
                    uncertainty_raw=unc["raw"],
                    uncertainty_noise_adjusted=unc["noise_adjusted"],
                    mae=err["mae"], one_minus_pds=err["one_minus_pds"],
                    effect_size=effect, target_symbol=d.target_symbol[calib_idx])
print("\\nsaved ->", out_dir)
'''

UNC_PLOT_CELL = '''\
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sstats

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
u = unc["noise_adjusted"]
ax[0].scatter(u, err["mae"], s=14, alpha=.6, c="#4C78A8")
ax[0].set_xlabel("epistemic uncertainty (noise-adjusted)")
ax[0].set_ylabel("held-out MAE")
ax[0].set_title(f"rho = {sstats.spearmanr(u, err['mae']).statistic:+.3f}")

ax[1].scatter(effect, u, s=14, alpha=.6, c="#F58518")
ax[1].set_xlabel("true effect size (L2 norm)"); ax[1].set_ylabel("uncertainty")
ax[1].set_title("Does uncertainty merely re-discover effect size?")

q = np.argsort(u); k = max(len(u) // 10, 1)
ax[2].bar(["lowest 10%", "highest 10%"],
          [err["mae"][q[:k]].mean(), err["mae"][q[-k:]].mean()],
          color=["#54A24B", "#E45756"])
ax[2].set_ylabel("mean held-out MAE"); ax[2].set_title("Error in the uncertainty tails")

plt.tight_layout()
fd = os.path.join(OUT_ROOT, "figures"); os.makedirs(fd, exist_ok=True)
plt.savefig(os.path.join(fd, "uncertainty_calibration_v1.png"), dpi=120); plt.show()
'''

ORACLE_PROTOCOL_CELL = '''\
al = make_active_learning_split(splits, n_initial=300, split_seed=SPLIT_SEED)
oracle = VirtualOracle(d.delta, al["candidate_idx"], batch_size=20, n_rounds=10)

print(f"initial labelled : {al['n_initial']}")
print(f"candidate pool   : {al['n_candidates']}")
print(f"fixed eval set   : {al['n_eval']}  (drawn from 'dev')")
print(f"budget           : {oracle.n_rounds} rounds x {oracle.batch_size} "
      f"= {oracle.total_budget} labels")

assert not set(al["candidate_idx"]) & set(al["eval_idx"]), "pool and eval must be disjoint"
assert not set(al["candidate_idx"]) & set(splits["final_idx"]), "final must stay untouched"
print("\\ndisjointness assertions passed")
'''

ORACLE_VIOLATION_CELL = '''\
rng = np.random.default_rng(0)
cands = oracle.remaining_candidates()
print(f"a policy sees {len(cands)} candidate INDICES and no labels at all\\n")

def must_fail(description, fn):
    try:
        fn()
    except OracleViolation as e:
        print(f"  refused  {description}\\n           -> {e}")
    else:
        raise AssertionError(f"{description} should have been refused")

must_fail("a batch of the wrong size", lambda: oracle.query(cands[:5]))
must_fail("a batch containing duplicates",
          lambda: oracle.query(np.concatenate([cands[:19], cands[:1]])))
must_fail("a target outside the candidate pool",
          lambda: oracle.query(np.concatenate([cands[:19], al["eval_idx"][:1]])))
print(f"\\nno labels revealed by any refused call: labels_used = {oracle.labels_used}")
'''

ORACLE_ROUND_CELL = '''\
first = rng.choice(cands, size=20, replace=False)
labels = oracle.query(first)
print(f"round 1 revealed {labels.shape[0]} profiles of {labels.shape[1]} genes")
print(f"labels_used={oracle.labels_used}  rounds_used={oracle.rounds_used}  "
      f"remaining={len(oracle.remaining_candidates())}")

must_fail("re-querying an already-revealed target",
          lambda: oracle.query(np.concatenate(
              [first[:1], oracle.remaining_candidates()[:19]])))

print("\\nthe full label matrix is not reachable from any public attribute:")
print("  public attrs:", [a for a in vars(oracle) if not a.startswith("_")])
'''

ORACLE_AUDIT_CELL = '''\
while oracle.rounds_used < oracle.n_rounds:
    pick = rng.choice(oracle.remaining_candidates(), size=20, replace=False)
    oracle.query(pick)

oracle.assert_protocol_satisfied()
audit = oracle.audit()
for k, v in audit.items():
    print(f"  {k:26s} {v}")
print("\\nprotocol satisfied: 10 rounds, 20 distinct labels each, 200 total, no duplicates.")

with open(os.path.join(out_dir, "oracle_audit.json"), "w") as fh:
    json.dump({"audit": audit, "log": oracle.log, "split_seed": SPLIT_SEED}, fh,
              indent=2, default=str)
'''

AL_PROTOCOL_CELL = '''\
al = make_active_learning_split(splits, n_initial=300, split_seed=SPLIT_SEED)
eval_idx = al["eval_idx"]
sig_eval = M.significant_gene_mask(d.delta[eval_idx], d.control_delta)
ROUNDS, BATCH, EPOCHS = 10, 20, 40
loop_cfg = TrainConfig(seed=0, n_components=N_COMPONENTS, select_on="loss",
                       max_epochs=EPOCHS, patience=EPOCHS)   # fixed budget, no early stop
print(f"{ROUNDS} rounds x {BATCH} = {ROUNDS*BATCH} labels "
      f"| fixed eval set {len(eval_idx)} targets, disjoint from the pool")
'''

AL_RUNNER_CELL = '''\
def run_policy(policy, rng_seed):
    oracle = VirtualOracle(d.delta, al["candidate_idx"], BATCH, ROUNDS)
    rng = np.random.default_rng(rng_seed)
    labelled = al["initial_idx"].copy()
    current = training_view(d.delta, labelled, splits["val_idx"])
    curve, logs = [], []

    def refit(lab):
        # The basis comes from training rows, so refit it on the labelled set each round:
        # freezing round 0 goes stale, fitting over the whole pool would leak.
        fs, f_all = F.build_features(current, tcol, lab, d.gene_stats, N_COMPONENTS)
        ens = E.train_deep_ensemble(f_all, current, tcol, lab, splits["val_idx"],
                                    fs.basis, fs.mean_profile, loop_cfg,
                                    model_seeds=MODEL_SEEDS, device=device, verbose=False)
        return f_all, ens

    errors = []

    def score(feats_, ens_):
        p = ens_.predict_mean(feats_[eval_idx], tcol[eval_idx], device=device)
        errors.append(M.mae(p, d.delta[eval_idx]))
        return M.evaluate(p, d.delta[eval_idx], tcol[eval_idx], sig_eval)["pds_cosine"]

    feats_, ens_ = refit(labelled)
    curve.append(score(feats_, ens_))

    for rnd in range(1, ROUNDS + 1):
        cands = oracle.remaining_candidates()
        mp = ens_.predict(feats_[cands], tcol[cands], device=device)
        u = E.per_target_uncertainty(mp, d.control_delta)["raw"]
        pick = A.select_batch(policy, cands, mp.mean(axis=0), u, labelled,
                              batch_size=BATCH, feats=feats_[cands],
                              labelled_feats=feats_[labelled], rng=rng)
        current[pick] = oracle.query(pick)
        labelled = np.concatenate([labelled, pick])
        feats_, ens_ = refit(labelled)
        curve.append(score(feats_, ens_))
        logs.append({"round": rnd, "symbols": d.target_symbol[pick].tolist(),
                     "eval_pds": curve[-1]})

    oracle.assert_protocol_satisfied()
    return {"policy": policy, "rng_seed": rng_seed, "curve_pds": curve,
            "curve_mae": errors, "alc_auc_mae": A.replay_auc(errors),
            "alc_auc_pds": A.replay_auc(curve), "rounds": logs,
            "oracle_audit": oracle.audit()}

print("run_policy defined")
'''

AL_RUN_CELL = '''\
runs = []
for s in [0, 1, 2, 3, 4]:
    r = run_policy("random", s); runs.append(r)
    print(f"  random seed {s}: ALC-AUC={r['alc_auc_pds']:.4f}")
for p in ("uncertainty", "diversity", "combined"):
    r = run_policy(p, 0); runs.append(r)
    print(f"  {p:12s}: ALC-AUC={r['alc_auc_pds']:.4f}")
'''

AL_COMPARE_CELL = '''\
rand = [r for r in runs if r["policy"] == "random"]
base = float(np.mean([r["alc_auc_pds"] for r in rand]))
base_sd = float(np.std([r["alc_auc_pds"] for r in rand], ddof=1))

print(f"{'policy':14s} {'ALC-AUC':>9s} {'vs random':>11s} {'beats?':>8s} {'> spread?':>10s}")
print("-" * 56)
print(f"{'random (x5)':14s} {base:9.4f} {'--':>11s} {'--':>8s} {'--':>10s}")
for r in runs:
    if r["policy"] == "random":
        continue
    dl = r["alc_auc_pds"] - base
    print(f"{r['policy']:14s} {r['alc_auc_pds']:9.4f} {dl:+11.4f} "
          f"{str(dl > 0):>8s} {str(dl > base_sd):>10s}")
print(f"\\nrandom-seed spread (sd over 5 seeds): {base_sd:.4f}")
print("A margin smaller than this spread is not evidence of a better policy.")

with open(os.path.join(out_dir, "active_learning.json"), "w") as fh:
    json.dump({"runs": runs, "baseline_alc_auc_pds": base,
               "baseline_alc_auc_sd": base_sd, "split_seed": SPLIT_SEED}, fh,
              indent=2, default=str)
'''

AL_PLOT_CELL = '''\
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 5.5))
rounds = np.arange(0, ROUNDS + 1)
R = np.array([r["curve_pds"] for r in rand])
ax.fill_between(rounds, R.min(0), R.max(0), alpha=.2, color="#9D9D9D",
                label="Uniform Random (5-seed range)")
ax.plot(rounds, R.mean(0), "--", c="#5A5A5A", lw=2, label="Uniform Random (mean)")
for r, c in zip([x for x in runs if x["policy"] != "random"],
                ["#E45756", "#54A24B", "#4C78A8"]):
    ax.plot(rounds, r["curve_pds"], "-o", ms=4, c=c,
            label=f"{r['policy']} (AUC {r['alc_auc_pds']:.4f})")
ax.set_xlabel("acquisition round (20 labels each)")
ax.set_ylabel("PDS on the fixed evaluation set")
ax.set_title(f"{CELL_LINE}: 10-round active-learning benchmark")
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout()
fd = os.path.join(OUT_ROOT, "figures"); os.makedirs(fd, exist_ok=True)
plt.savefig(os.path.join(fd, f"learning_curve_{CELL_LINE}_v1.png"), dpi=120); plt.show()
'''


def build_phase2(md, code, header, bootstrap):
    """Return {filename: [cells]} for notebooks 05-09."""
    nbs = {}

    nbs["05_uncertainty_estimation_v1.ipynb"] = [
        header("05 — Uncertainty Estimation", "v1",
               "Train a three-member deep ensemble with identical training targets and "
               "independent initialisation seeds, produce per-target epistemic "
               "uncertainty, and measure its calibration against held-out error on a "
               "dedicated calibration partition.",
               "Both `.h5ad` files; the `virtualcell` package.",
               "`$OUT_ROOT/phase2_corrected/<cell_line>/uncertainty_calibration.json` and "
               "`uncertainty_calib.npz`.",
               extra="""
## Protocol notes
Calibration is measured on the **calib** partition, disjoint from train, val, dev and the
reserved final split. It is reported **stratified by effect size**: Phase 1 measured that
per-target error tracks effect size, so an unstratified correlation can look healthy while
the ensemble has only learned to flag the null targets."""),
        md("## 1. Bootstrap"), code(bootstrap),
        md("## 2. Load data and partitions"), code(PHASE2_SETUP),
        md("""## 3. Three-member deep ensemble (item 7)

Members differ **only** in `model_seed`. Because `split_seed` and `model_seed` are now
separate arguments, the spread below is genuinely epistemic rather than a split artefact —
something Phase 1 could not establish, since one `--seed` drove both."""),
        code(ENSEMBLE_CELL),
        md("## 4. Per-target uncertainty and calibration (items 8–9)"),
        code(CALIB_CELL),
        md("""### Reading this

`noise_adjusted` subtracts the per-gene measurement-noise floor estimated from the
non-targeting replicate rows before averaging, so disagreement below the assay's own noise
contributes nothing. The stratified rows are the honest test: if the overall correlation is
driven entirely by effect size, the within-stratum correlations collapse toward zero."""),
        md("## 5. Why the correlation is weak — diagnostics"),
        code(DIAGNOSTIC_CELL),
        md("## 6. Does the ensemble predict better than a single member?"),
        code(ENS_VS_SINGLE_CELL),
        md("## 7. Diagnostic plots"), code(UNC_PLOT_CELL),
        md("""---
### Next
`06_virtual_oracle_v1.ipynb` — the oracle interface and its leakage guarantees."""),
    ]

    nbs["06_virtual_oracle_v1.ipynb"] = [
        header("06 — Virtual Oracle", "v1",
               "Exercise the simulated oracle that reveals rows of the archived Replogle "
               "benchmark matrix, and demonstrate that its budget and leakage rules are "
               "enforced in code rather than trusted to the caller.",
               "Both `.h5ad` files; the `virtualcell` package.",
               "`$OUT_ROOT/phase2_corrected/<cell_line>/oracle_audit.json`.",
               extra="""
## What this is
A software evaluation interface over **pre-existing, already-published measurements**.
Nothing is performed or proposed in a laboratory: 'querying the oracle' means reading a row
of a matrix that has been publicly available on figshare since 2022."""),
        md("## 1. Bootstrap"), code(bootstrap),
        md("## 2. Load data and partitions"), code(PHASE2_SETUP),
        md("""## 3. Build the acquisition protocol (item 11)

The evaluation set is drawn from `dev`, disjoint from the candidate pool, so acquiring a
gene can never change what the learning curve is measured on. `final` stays untouched."""),
        code(ORACLE_PROTOCOL_CELL),
        md("""## 4. The guarantees, demonstrated

Each call below *attempts* a violation and shows it refused. This is the evidence that a
policy cannot read a label it has not paid for — the rules forbid simulating oracle access
by quietly reading held-out labels before selection."""),
        code(ORACLE_VIOLATION_CELL),
        code(ORACLE_ROUND_CELL),
        md("## 5. Run the remaining nine rounds and audit the protocol"),
        code(ORACLE_AUDIT_CELL),
        md("""---
### Next
`07_active_learning_benchmark_v1.ipynb` — the policy comparison and ALC-AUC."""),
    ]

    nbs["07_active_learning_benchmark_v1.ipynb"] = [
        header("07 — Active Learning Benchmark", "v1",
               "Run the 10-round loop under four acquisition policies, measure ALC-AUC on "
               "a fixed evaluation set disjoint from the acquisition pool, and compare "
               "against Uniform Random Acquisition averaged over five seeds.",
               "Both `.h5ad` files; the `virtualcell` package.",
               "`$OUT_ROOT/phase2_corrected/<cell_line>/active_learning.json` and the learning-curve "
               "figure.",
               extra="""
## Expected runtime
Each policy run retrains a 3-member ensemble 11 times (round 0 plus 10 rounds). Five random
seeds plus three policies is 264 model fits — budget roughly 30–60 minutes on CPU. This is
the one part of the project where a GPU genuinely helps.

The faster equivalent is the command line:
`python scripts/run_phase2.py --cell-line K562` (add `--quick` for a 3-round smoke test)."""),
        md("## 1. Bootstrap"), code(bootstrap),
        md("## 2. Load data and partitions"), code(PHASE2_SETUP),
        md("""## 3. Fixed protocol

Only train supplies the initial 300 and candidate pool. Checkpoints use validation only. The development panel stays fixed. Both areas exclude round zero.

Set **before** any policy runs, so no policy can be tuned against the measurement. Every
policy retrains an identical 3-member ensemble on the same fixed epoch budget, so
differences reflect *which labels were acquired* rather than training luck."""),
        code(AL_PROTOCOL_CELL),
        code(AL_RUNNER_CELL),
        md("""## 4. Uniform Random over five seeds (item 12), then the three policies (item 13)

Random runs first, deliberately: the bar is fixed before anything is compared against it."""),
        code(AL_RUN_CELL),
        md("""## 5. ALC-AUC comparison (item 14)

The seed spread is reported alongside the margins. Phase 1 measured that per-target error
tracks effect size, which predicts that pure uncertainty sampling will spend its budget on
the loudest perturbations — the ones already predicted best — and may lose to random."""),
        code(AL_COMPARE_CELL),
        md("## 6. Learning curves"), code(AL_PLOT_CELL),
        md("""---
### Phase 2 ends here

Notebook 08 runs Phase 2.5. Earlier results using the old pool are archived in
`docs/PHASE_2_COMPLETION_REPORT.md`."""),
    ]
    for cells in nbs.values():
        cells[0]["source"] = [line.replace("1 (Stage 1 predictor)", "2 (active learning)")
                              for line in cells[0]["source"]]
    nbs["08_phase25_replay_v1.ipynb"] = [
        md("""# Phase 2.5 | Model comparison and active learning

Attach the repository folders src, scripts and configs together, preserving their layout.
Attach the two normalized H5AD files as in notebook 00. The worker uses the same locked
splits, three-member ensemble, calibration checks and oracle as the local run.

The default runs both lines sequentially within the notebook. Choose one line in LINES
for a separate Kaggle session. The shorter smoke run only checks the software."""),
        code(bootstrap),
        md("## 1. Select the datasets and create an isolated output directory"),
        code("""from datetime import datetime, timezone
from pathlib import Path
import json, subprocess

LINES = ("K562", "RPE1")
SMOKE = False
repo = Path(_pkg).resolve().parent
worker = repo / "scripts" / "run_phase25.py"
config = repo / "configs" / "phase25.json"
if not worker.is_file() or not config.is_file():
    raise FileNotFoundError("Attach src, scripts and configs together under the repository root.")
data = find_data_dir(required=LINES)
run_id = datetime.now(timezone.utc).strftime("nb_%Y%m%dT%H%M%SZ")
base = Path(OUT_ROOT) if ON_KAGGLE else repo / "outputs"
out = base / ("phase25_smoke" if SMOKE else "phase25") / run_id
out.mkdir(parents=True, exist_ok=False)
print(out)"""),
        md("""## 2. Run or resume

Each line writes its own log. Rerun this cell with the same output directory to
resume from a saved round. The supervised comparison follows both starting subsets."""),
        code("""for line in LINES:
    args = [sys.executable, "-B", "-u", str(worker), "--line", line, "--out", str(out),
            "--data-dir", data, "--config", str(config)]
    if SMOKE:
        args.append("--smoke")
    log = out / (line + ".log")
    with log.open("ab") as stream:
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(errors="replace")[-2500:])
        result.check_returncode()"""),
        md("""## 3. Examine the paired margins and the separate supervised scores

A positive PDS difference and a negative MAE difference favor the policy over random.
Development scores are provisional. DES and delta Pearson on selected genes are
local surrogates. The final partition stays reserved."""),
        code("""for line in LINES:
    results = json.loads((out / line / "summary.json").read_text())
    print(line, "mean differences over starting subsets")
    for policy, row in results["vs_random_mean"].items():
        print(f"{policy:22}  PDS {row['selected_pds_auc']:+.5f}  MAE {row['selected_mae_auc']:+.5f}")
    fitted = json.loads((out / line / "supervised.json").read_text())
    for key in ("selected", "ridge", "mean"):
        print(key, fitted["dev"][key])"""),
    ]
    setup = "".join(nbs["08_phase25_replay_v1.ipynb"][3]["source"])
    runner = "".join(nbs["08_phase25_replay_v1.ipynb"][5]["source"])
    nbs["09_phase26_replay_v1.ipynb"] = [
        md("""# Phase 2.6 | Active learning and fidelity

Use both existing pseudobulk files and the repository folders src, scripts and configs.
The CPU worker chooses a predictor using only the starting labels. Every simulated
policy uses the same development panel, model settings and 200-label budget.

The notebook runs one line at a time. The local launcher can run both in parallel."""),
        code(bootstrap),
        md("## 1. Set LINES and SMOKE before running the benchmark"),
        code(setup.replace("phase25", "phase26")),
        md("""## 2. Run the comparisons

Rerun this cell to resume from the latest saved round. Each line has a separate log.
A full run compares four starting subsets, with five uniform random runs per subset."""),
        code(runner),
        md("""## 3. Check the preselected policy and paired comparisons

Positive PDS, DES and Pearson differences are favorable. Lower MAE is better.
DES and delta Pearson are local surrogates. Each policy is compared with the mean of
the random runs for the same starting subset. Compare the selected model with the
reference on the same batches to isolate the effect of changing the predictor."""),
        code("""for line in LINES:
    summary = json.loads((out / line / "summary.json").read_text())
    primary = summary["primary_policy"]
    print(line, "primary policy", primary, "starts", len(summary["start_seeds"]))
    for method, table in summary["methods"].items():
        print(method, "random AUCs", table["random_mean"])
        for policy, row in table["policies"].items():
            print(policy, "PDS wins", row["pds_wins"], "mean differences", row["mean_delta"])
    report = json.loads((out / line / "supervised.json").read_text())
    print("Supervised variant", report["variant"])
    for method, row in report["dev"].items():
        print(method, row)"""),
    ]
    nbs["10_stage1_heterogeneous_v1.ipynb"] = [
        md("""# Stage 1 | Heterogeneous ensemble and ablations

Attach both Replogle H5AD files and the src, scripts and configs folders of the
repository. Use an environment containing cell-eval2 0.22.0 and XGBoost 3.0.0.
The benchmark uses signed pseudobulk profiles. DE overlap uses locally estimated
gene sets because these files do not provide paired cell-level Wilcoxon results.

The two-line benchmark runs sequentially in the notebook to limit memory use.
The background launcher runs both workers in parallel on the development machine."""),
        code(bootstrap),
        md("## 1. Find the benchmark and check the environment"),
        code("""from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata as metadata
import json, subprocess
repo = Path(_pkg).resolve().parent
worker = repo / "scripts" / "run_phase27.py"
data = find_data_dir(required=("K562", "RPE1"))
base = Path(OUT_ROOT) if ON_KAGGLE else repo / "outputs"
out = base / "phase27" / datetime.now(timezone.utc).strftime("nb_%Y%m%dT%H%M%SZ")
assert worker.is_file() and (repo / "configs/phase27.json").is_file()
for package in ("cell-eval2", "xgboost", "numpy", "scikit-learn", "torch"):
    print(package, metadata.version(package))
print(out)"""),
        md("""## 2. Fit, freeze and evaluate

Each worker uses three training folds for weights and a separate validation panel for
the correction. Only the locked model enters the development comparison.
The reserved final set remains unscored."""),
        code("""for line in ("K562", "RPE1"):
    subprocess.run([sys.executable, "-B", str(worker), "--line", line, "--data-dir", data,
                    "--out", str(out)], check=True)
subprocess.run([sys.executable, "-B", str(repo / "scripts/report_phase27.py"),
                "--run", str(out)], check=True)"""),
        md("""## 3. Inspect the ablations

Compare the ensemble with each single family, each two-family variant, an equal
mixture, Phase 2.6 and the mandatory baselines. The sign score in older reports
is shown separately from overlap."""),
        code("""from IPython.display import Markdown, display
display(Markdown((out / "EVAL_REPORT.md").read_text(encoding="utf-8")))"""),
    ]
    nbs["11_phase30_stacking_v1.ipynb"] = [
        md("""# Phase 3.0 | Cross-fitted stacking and dispersion calibration

Attach both Replogle H5AD files and the repository's src, scripts and configs
folders. Use an environment with cell-eval2 0.22.0, XGBoost 3.0.0 and Optuna.

This cycle starts from one diagnosis: out-of-fold, every model family reproduces
only 15 to 36 percent of the true response magnitude. Cosine PDS scores the angle
of the mean profile plus the deviation, so a shrunken deviation hands the shared
mean control of the measured quantity. The worker recalibrates that scale, and
lets a cross-fitted selection drop a family, which the Phase 2.7 search could not.

Nothing here reads the reserved final partition. The development panel is scored
once, after the checkpoint is on disk."""),
        code(bootstrap),
        md("## 1. Locate the benchmark and check the environment"),
        code("""from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata as metadata
import json, subprocess
repo = Path(_pkg).resolve().parent
worker = repo / "scripts" / "run_phase30.py"
data = find_data_dir(required=("K562", "RPE1"))
base = Path(OUT_ROOT) if ON_KAGGLE else repo / "outputs"
out = base / "phase30" / datetime.now(timezone.utc).strftime("nb_%Y%m%dT%H%M%SZ")
SMOKE = False      # True runs two folds, three Optuna trials and one-epoch networks
assert worker.is_file() and (repo / "configs/phase30.json").is_file()
for package in ("cell-eval2", "xgboost", "optuna", "numpy", "scikit-learn", "torch"):
    print(package, metadata.version(package))
print(out)"""),
        md("""## 2. Fit, freeze and evaluate

Each stage writes its own JSON, so rerunning this cell resumes at the first
missing stage instead of reselecting anything. Budget is about six minutes per
cell line on one thread: sixty Optuna trials for the kernel, an eight-point
predeclared grid for the network, then stacking over eighty rules."""),
        code("""cmd = [sys.executable, "-B", str(worker), "--data-dir", str(data), "--out", str(out)]
for line in ("K562", "RPE1"):
    subprocess.run(cmd + ["--line", line] + (["--smoke"] if SMOKE else []), check=True)
subprocess.run([sys.executable, "-B", str(repo / "scripts/report_phase30.py"),
                "--base", str(out.parent), "--run", out.name], check=True)"""),
        md("""## 3. Read the error analysis the experiments were chosen from

Dispersion is the mean deviation of the prediction divided by the mean deviation
of the truth. One means the prediction varies across targets as much as the truth
does. Residual correlation above 0.98 against the Perturbation-Mean baseline means
a family is a shrunken mean predictor and contributes nothing of its own."""),
        code("""for line in ("K562", "RPE1"):
    diag = json.loads((out / line / "diagnostics.json").read_text())
    print(line, "out-of-fold, Phase 2.7 parameters")
    for family, row in diag["families"].items():
        print(f"  {family:16} PDS {row['pds_cosine']:.5f}  MAE {row['mae']:.5f}"
              f"  dispersion {row['dispersion_ratio']:.3f}")
    print("  XGBoost residual vs Perturbation-Mean:",
          round(diag["residual_correlation"]["xgboost|mean"], 4))
    print("  oracle reconstruction MAE:",
          {r['rank']: round(r['mae'], 5) for r in diag["reconstruction_mae"]})"""),
        md("""## 4. Inspect the selection, then the development comparison

The stacking weights come from training folds, the correction from validation and
the uncertainty calibrator from the calibration partition. Overlap columns use
locally estimated gene sets and are proxies, never an official DES score."""),
        code("""for line in ("K562", "RPE1"):
    locked = json.loads((out / line / "locked.json").read_text())
    print(line, locked["stack_rule"], locked["weights"], locked["correction"])
    scores = json.loads((out / line / "scores.json").read_text())
    for name in ("mean", "ridge", "phase26", "phase27", "phase30", "truth"):
        row = scores[name]
        print(f"  {name:9} PDS {row['pds_cosine']:.5f}  L1 {row['pds_l1']:.5f}"
              f"  overlap {row['des_overlap_proxy']:.5f}  MAE {row['mae']:.5f}"
              f"  dispersion {row['dispersion_ratio']:.3f}")"""),
        md("""## 5. The trade-off, and the uncertainty check

The deviation gain moves discrimination and absolute error together. The selected
point is the largest gain whose validation MAE still beats both mandatory
baselines. Uncertainty is reported with its correlation against the true response
magnitude alongside, so magnitude re-discovery stays visible."""),
        code("""from IPython.display import Image, Markdown, display
display(Markdown((out / "PHASE30_REPORT.md").read_text(encoding="utf-8")))
for figure in ("gain_tradeoff.png", "dispersion.png", "uncertainty_calibration.png"):
    display(Image(filename=str(out / figure)))"""),
        md("""## 6. Verify that the frozen checkpoints reload exactly

A served model must reproduce the predictions it was scored on. This is the same
health check an inference service should run at startup."""),
        code("""subprocess.run([sys.executable, "-B", str(repo / "scripts/verify_phase30.py"),
                "--run", out.name, "--checkpoints", str(out),
                "--data-dir", str(data)], check=True)"""),
    ]
    return nbs
