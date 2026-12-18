# MED-01 — Virtual Cell with a paired-screen prior

A second, independent MED-01 entry. It shares the teammate repository's data loader,
splits and metric code — deliberately, so that every number below is computed on the
*same target genes* with the *same metric functions* and a comparison is like-for-like
rather than an artefact of two reimplementations. Nothing in that repository is written to.

## The one-sentence idea

**A paired screen in the other cell line is a stronger frozen prior than an annotation
graph — for predicting a perturbation's response, and for deciding which perturbation to
measure next.** 2,055 of K562's 2,057 target genes were also screened in RPE1, over a
shared panel of 7,226 genes. That file is an approved input and is already on disk.

## What that buys, measured

| | K562 dev | RPE1 dev |
|---|---|---|
| Single-line kernel (reproduces the peer's best single model) | PDS-L1 0.5945 | 0.5964 |
| **+ paired-screen prior** | **PDS-L1 0.6502** | **0.6504** |
| MAE, same model vs Perturbation-Mean | 0.1045 vs 0.1126 | 0.1485 vs 0.1612 |
| Uncertainty, Spearman rho vs held-out MAE | **+0.391** | **+0.404** |
| Donor screen predicts measurability | AUC 0.826 | AUC 0.802 |
| **Stage 2 Δ ALC-AUC vs Uniform Random**, best policy | **+0.01024**, 3/3 starts | **+0.01055**, 3/3 starts |

The transfer term improves PDS, MAE and the DES surrogate **at the same time**, which is
why it is reported at its fidelity-optimal calibration rather than at the PDS argmax.

Both mandatory gates pass on both cell lines: strictly better than Perturbation-Mean on PDS
(§1.4), and strictly better than Uniform Random on ALC-AUC at every starting subset (§2.2).
Removing the paired screen removes both: the predictor reduces to the single-line model
bit-for-bit, and the acquisition gain goes to zero (§2.7).

## Layout

```
src/vcnext/
  compat.py          read-only bridge to the peer package (loader, splits, metrics)
  transfer.py        donor-prior construction: align, mask, calibrate, cache
  model.py           transfer-anchored kernel ridge + GP posterior variance
  acquisition2.py    random, uncertainty, magnitude, diversity, typiclust,
                     donor_typiclust, effect_weighted, donor_strength, volatility
  serve.py           peer inference-engine adapter; applies the frozen deviation gain
  loop.py            the 10-round oracle loop, with an oracle that enforces its contract
  evalx.py           scoring, incl. the noise-floor-restricted panel
scripts/             01 pairing audit · 02 Stage 1 · 03 measurability prior
                     04 Stage 2 loop · 05 uncertainty · 06 summarise
                     07 seed replication · 09 donor-free control · 10 diagnostics
                     11 three-way decomposition · 12 inference conformance
                     13 peer-evaluator comparison · 15 gain selection
                     16 gain replication
service/             FastAPI service + dashboard (live oracle swap, live 10-round loop)
tests/test_vcnext.py 30 checks; the claims stand or fall with them
docs/                METHOD.md, LIMITATIONS.md
EVAL_REPORT.md       the required deliverable
```

## Run it

```bash
pip install numpy scipy h5py scikit-learn fastapi uvicorn
# the two approved archives, into data/
curl -L -o data/K562_essential_normalized_bulk_01.h5ad https://ndownloader.figshare.com/files/35780870
curl -L -o data/rpe1_normalized_bulk_01.h5ad           https://ndownloader.figshare.com/files/35775512

python3 -W ignore tests/test_vcnext.py          # 30 checks, ~2 min
python3 -W ignore scripts/01_pairing_audit.py   # is the pairing real?
python3 -W ignore scripts/02_stage1_transfer.py # Stage 1 ablation ladder
python3 -W ignore scripts/03_measurability_prior.py
python3 -W ignore scripts/04_stage2_loop.py     # the 10-round benchmark
python3 -W ignore scripts/06_summarise_stage2.py
python3 -W ignore scripts/05_uncertainty.py

python3 -m uvicorn service.app:app --port 8077  # then open http://127.0.0.1:8077
```

Startup builds the two donor priors (~20 s) and caches them under `cache/`, keyed by both
files' fingerprints, so every later start is under a second — which is what makes the live
oracle swap demonstrable rather than a thing you wait for.

## The live stage

The handbook makes it a disqualifier if the app cannot switch the hidden oracle to a
freshly seeded blind split, or from K562 to RPE1, live on stage. A read-only API that
replays saved curves cannot do that — there is no run on disk for a split that did not
exist until the judge asked for it. So here the loop is a job:

```bash
curl -X POST localhost:8077/api/oracle -H 'content-type: application/json' \
     -d '{"cell_line":"RPE1","split_seed":31337}'        # mint it, leakage-checked
curl -X POST localhost:8077/api/runs   -H 'content-type: application/json' \
     -d '{"oracle_id":"orc_...","policies":["effect_weighted","random"],"seeds":3}'
curl localhost:8077/api/runs/run_...                     # poll; the curve fills in live
```

## Reading the results honestly

Read `EVAL_REPORT.md` for the numbers and `docs/LIMITATIONS.md` before quoting any of
them. Two things in particular:

* **Every active-learning margin is reported next to the random-seed spread it has to
  clear.** A margin smaller than that spread is reported as inside the band.
* **The paired-screen prior is the whole of the Stage 1 gain.** On RPE1's 69 dev targets
  that were never screened in K562, the model scores PDS-L1 0.500 — chance. That stratum
  is reported separately rather than averaged away.
