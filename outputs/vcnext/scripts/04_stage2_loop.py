"""Stage 2: run every policy against the random band, on both cell lines."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat
from vcnext.transfer import build_donor_prior
from vcnext.model import KernelWeights
from vcnext.loop import run_loop
from vcnext.evalx import null_floor_mask
from vcnext.compat import vsplits

ap = argparse.ArgumentParser()
ap.add_argument("--lines", default="K562,RPE1")
ap.add_argument("--split-seed", type=int, default=20261218)
ap.add_argument("--starts", type=int, default=3)
ap.add_argument("--random-seeds", type=int, default=5)
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--batch", type=int, default=20)
ap.add_argument("--n-initial", type=int, default=300)
ap.add_argument("--policies", default="uncertainty,magnitude,diversity,typiclust,"
                                      "donor_typiclust,effect_weighted,donor_strength")
ap.add_argument("--out", default="outputs/stage2")
ap.add_argument("--model-single", action="store_true",
                help="Keep the paired screen available to the ACQUISITION POLICY but "
                     "remove it from the PREDICTOR (donor kernel 0, centering 0). "
                     "Separates 'donor needed in the model' from 'donor needed in the "
                     "policy' -- the one ablation --donor-free cannot isolate.")
ap.add_argument("--donor-free", action="store_true",
                help="Run the loop on a SINGLE-LINE model: the donor prior is blanked, so "
                     "every signal a policy sees -- features, predicted magnitude, GP "
                     "variance -- is computed without the paired screen. This is the "
                     "control for whether effect-size seeking needs the paired screen at "
                     "all, since the default model is donor-informed and its own predicted "
                     "magnitude therefore cannot separate the two.")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# Stage 1 selected these on val; Stage 2 inherits them frozen and never re-tunes.
WEIGHTS = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)
# The donor-free control keeps the symbol-prefix block, because that is what the published
# single-line comparison model has -- the only thing removed is the paired screen.
SINGLE_WEIGHTS = KernelWeights(response=0.8, donor=0.0, name=1.0, alpha=0.5, centering=0.0)
START_SEEDS = [20261218, 9137, 777]

for line in args.lines.split(","):
    t0 = time.time()
    rec = compat.load(line)
    don = compat.load("RPE1" if line == "K562" else "K562")
    prior = build_donor_prior(rec, don, rank=64)
    weights = WEIGHTS
    if args.donor_free:
        import numpy as _np
        from vcnext.transfer import DonorPrior
        prior = DonorPrior(rec.cell_line, don.cell_line, don.fingerprint,
                           _np.zeros_like(prior.have), _np.zeros_like(prior.aligned),
                           _np.zeros_like(prior.profile), _np.zeros_like(prior.strength),
                           {**prior.audit, "blanked": True})
        weights = SINGLE_WEIGHTS
        print("  !! DONOR-FREE CONTROL: paired screen blanked, single-line model",
              flush=True)
    elif args.model_single:
        # Prior stays REAL -- the policy still sees donor_strength/profile/have -- but the
        # predictor is the published single-line model.  If the Stage 2 gain survives
        # this, the paired screen is an experiment-selection tool and needs no change to
        # anyone's predictor; if it collapses, the two halves are genuinely coupled.
        weights = SINGLE_WEIGHTS
        print("  !! MODEL-SINGLE: predictor is single-line, policy keeps the paired "
              "screen", flush=True)
    sp = vsplits.make_target_splits(rec.target_key, split_seed=args.split_seed)
    dv = sp["dev_idx"]
    fmask, floor = null_floor_mask(rec.delta[dv], rec.control_delta)
    print(f"\n########## {line}  pool=train({len(sp['train_idx'])})  dev={len(dv)}  "
          f"measurable dev rows={int(fmask.sum())}/{len(dv)}", flush=True)

    runs = []
    def prog(p, s, r, pt):
        if r % 5 == 0 or r == args.rounds:
            print(f"      {p}/s{s} r{r:<2} pds_l1 {pt['pds_l1']:.4f} "
                  f"mae {pt['mae']:.5f}", flush=True)

    for si in range(args.starts):
        sseed = START_SEEDS[si]
        al = vsplits.make_active_learning_split(sp, n_initial=args.n_initial,
                                               split_seed=sseed)
        pool = np.concatenate([al["initial_idx"], al["candidate_idx"]])
        print(f"  -- start {sseed}: initial={len(al['initial_idx'])} "
              f"candidates={len(al['candidate_idx'])}", flush=True)
        jobs = [("random", s) for s in range(args.random_seeds)]
        # `effect_weighted` reserves 4 of every 20 places for uniform exploration, so it
        # has genuine acquisition-seed variance and is run with several seeds. The purely
        # deterministic policies have sd = 0 across acquisition seeds by construction --
        # running them three times would report a fake zero spread -- so their variation
        # comes from the starting subset instead.
        for p in args.policies.split(","):
            if not p:
                continue
            n = args.random_seeds if p == "effect_weighted" else 1
            jobs += [(p, s) for s in range(n)]
        for pol, aseed in jobs:
            r = run_loop(rec, prior, pool, al["initial_idx"], dv, pol,
                         rounds=args.rounds, batch=args.batch, acq_seed=aseed,
                         weights=weights, eval_floor_mask=fmask, progress=prog)
            r["start_seed"] = sseed
            runs.append(r)
            print(f"    {pol:<17} seed{aseed}  ALC-AUC(pds_l1) {r['alc_auc_pds_l1']:.5f}  "
                  f"meas(dev) {r['alc_auc_pds_l1_measurable']:.5f}  "
                  f"batch_measurable {r['mean_batch_measurable_frac']}", flush=True)

    json.dump({"line": line, "split_seed": args.split_seed,
               "donor_free": bool(args.donor_free),
               "model_single": bool(args.model_single),
               "weights": weights.__dict__, "prior_audit": prior.audit,
               "n_dev": int(len(dv)), "dev_measurable": int(fmask.sum()),
               "control_floor_l2": round(floor, 5),
               "fingerprints": {"recipient": rec.fingerprint, "donor": don.fingerprint},
               "runs": runs, "seconds": round(time.time() - t0, 1)},
              open(os.path.join(args.out, f"{line}.json"), "w"), indent=2, default=float)
    print(f"  wrote {args.out}/{line}.json in {time.time()-t0:.0f}s", flush=True)
