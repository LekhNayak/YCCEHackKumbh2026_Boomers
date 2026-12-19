# VCNext — PPT round copy deck

**Written for: you, to review and correct before the .pptx is built.**

Every number below carries a **Source** so a judge can check it and so the deck cannot
drift from the committed record. Figures with no traceable source were cut, not rounded.

Template followed: `JalSetu_BOOMERS_HackKumbh-1.pptx` — same 7 slides, same layouts,
fonts, colours, chip and card shapes, same section headings. The original file is never
modified.

> **Costing source — resolved.** Slide 6 leads on wet-lab cost and now carries a dollar
> figure, because one is published: **$30 per perturbation**, the lower-bound estimate in
> Huang et al. 2023 (bioRxiv `10.1101/2023.12.12.571389`), already used by the dashboard in
> `frontend/src/state/costAssumptions.ts`. It is labelled a lower bound on the slide, and
> the dashboard lets a lab substitute its own quote.

---

## SLIDE 1 — TITLE

| Slot | Copy |
|---|---|
| Team Name | **BOOMERS** |
| Team Leader Name | **Lekh Nayak** |
| Problem Statement | **Theme 01 · MedTech & Healthcare · MED-01** |
| | **The Virtual Cell — Perturbation Prediction & Active Learning** |
| Product name | **VCNext** |
| Sub-line | *the virtual cell, measured* |
| Tagline | **Predict the knockdown. Then pick the next one.** |
| Five pillar chips | `Predict` · `Calibrate` · `Triage` · `Acquire` · `Audit` |

---

## SLIDE 2 — TEAM DETAILS

Three stat chips: `3` team members · `24 h` prototype build · `2` cell lines: K562 · RPE1

| | Name | College | LinkedIn |
|---|---|---|---|
| **LN** Team Leader | Lekh Nayak | Sardar Patel Institute of Technology | `https://www.linkedin.com/in/lekh-nayak-9428aa280/` |
| **VT** Member 1 | Vedant Tamboli | Sardar Patel Institute of Technology | `https://www.linkedin.com/in/vedant-tamboli/` |
| **CS** Member 2 | **Chiranjan Sahu** | Sardar Patel Institute of Technology | `https://linkedin.com/in/chiranjan-sahu` |

Header line: `YCCE HackKumbh 2026 · PPT round`

---

## SLIDE 3 — PROPOSED SOLUTION

Section headings: `VCNEXT · THE VIRTUAL CELL` / `PROPOSED SOLUTION`
Engine chip (top-right, template's "Forecast engine · TFT + LightGBM" slot):
**`Stage 1 engine · paired-screen kernel transfer`**

### Headline

> **VCNext: predict an unseen CRISPRi knockdown, say how much to trust the prediction, and
> choose the next 20 genes to run.**

### Sub-headline

> We predict the pseudobulk transcriptome shift for a gene that has never been knocked down,
> attach a calibrated confidence to every readout gene, and feed that confidence into a
> 10-round acquisition loop that spends a fixed wet-lab budget where it buys the most.

### Three-step flow *(replaces Log / Verify & forecast / Alert & act)*

| # | Step | One line |
|---|---|---|
| **1** | **Predict** | Δ-expression across 8,563 readout genes for an unseen target |
| **2** | **Quantify** | Per-gene calibrated σ, and DE calls at BH α = 0.05 |
| **3** | **Choose** | The next 20 targets, scored against a 5-seed random baseline |

### `WHAT THE DATA FORCED · HOW WE BUILT FOR IT`

*(This is the template's 5-row pain/fix block. We audited the data before choosing a model,
and five measurements changed the architecture. This is the research behind the product.)*

**Hero stat:** **52.9%** — "of K562 perturbations do essentially nothing. This is the
mechanism behind the collapse-to-mean trap the problem statement warns about."
*Source: `docs/DATASET_AUDIT_REPORT.md:207` — fraction at or below the control 95th
percentile, K562 52.9% / RPE1 35.5%.*

| What we measured | What we built because of it | Source |
|---|---|---|
| **Half the library is near-null.** 52.9% of K562 rows sit at or below the 95th percentile of *control* rows. A model predicting the mean everywhere earns a fine MSE and scores 0.50 PDS. | **PDS is the selection metric, never MSE.** MAE is a guardrail gate, not an objective. | `DATASET_AUDIT_REPORT.md:207` |
| **The strongest signal is the one PDS throws away.** The target's own transcript falls in **90.9%** of K562 targets, median **−0.712**. But `cell-eval2`'s `pds_*` metrics exclude the target gene by default — a dip-only predictor scores **>0.9 PDS without exclusion and at chance with it**. | The dip gets **its own scalar head**, restored analytically after prediction and kept out of the main objective's way. | `DATASET_AUDIT_REPORT.md:188–190`, `RESEARCH_AND_ARCHITECTURE_DECISIONS.md:20–27` |
| **The obvious prior fails.** Genes that co-vary as readouts do *not* have similar knockdown profiles: r = **0.062** over 484,620 pairs. A 10-NN prior scored cosine **0.199** against **0.235 for simply predicting the global mean**. | **Never average over neighbours.** Any graph must have its mixing *learned*, not fixed — which is exactly what our GNN does, and why we ablated it. | `DATASET_AUDIT_REPORT.md:244–246` |
| **The response is only moderately low-rank.** 128 PCs explain **60.2%** of K562 variance (16 PCs: 40.6%; 512: 78.7%). | A **128-dim output basis** — a large, justified parameter saving — and we ablated k=32 to prove 16–32 dims throw away real biology. | `RESEARCH_AND_ARCHITECTURE_DECISIONS.md:37–40` |
| **The input is already the answer's units.** `.X` holds a z-normalised shift against non-targeting controls — one control state, already subtracted. | `f(target) → Δy`. Reconstructing absolute expression would **double-normalise**. Control state enters as per-gene baseline descriptors instead. | `RESEARCH_AND_ARCHITECTURE_DECISIONS.md:13–19` |

### Six feature cards

| Card | Copy |
|---|---|
| **Paired-screen transfer** | Reads the same gene's measured response in the *other* Replogle screen as a frozen prior — a measurement, not an annotation. Available for 2,055 of 2,057 K562 targets. |
| **Per-gene dispersion reallocation** | One amplitude constant is the wrong shape when the per-gene sd ratio has a median of 2.60 and a wide spread. Each readout gene gets its own matched ratio, shrunk back toward the constant. |
| **Calibrated uncertainty** | Per-gene σ whose rank correlation with actual error is **0.391 / 0.404** — nearly double the next best model. Drives acquisition. |
| **DEG significance calibration** | One scalar per line corrects the prediction's systematic under-dispersion so BH at α = 0.05 calls the number of DEGs actually observed: 604 vs 607 (K562), 1,139 vs 1,265 (RPE1). |
| **Active-learning loop** | 10 rounds × 20 genes against a hidden oracle, every arm scored against Uniform Random averaged over the 5 mandated seeds. |
| **Frozen-prior GNN** | GO + STRING as a graph: 16,213 nodes, 233k edges. Beats both mandatory baselines with **zero expression input**, and reaches 78% / 83% of the off-panel targets nothing else can represent. |

---

## SLIDE 4 — TECHNICAL APPROACH

Section headings: `TECHNICAL APPROACH` / `TECHNOLOGY STACK`

### Technology stack (6 rows, left column)

| Row | Copy |
|---|---|
| **Frontend** | React + Vite + TypeScript, Plotly/Recharts; 8 test files / 72 tests green, `tsc --noEmit` clean |
| **Backend** | FastAPI + pydantic; `PredictorAdapter` registry, live oracle swap, K562 ↔ RPE1 switch |
| **Stage 1 models** | `vcnext` kernel transfer (rank 32) · `phase26/27/30` panel geometry · prior GNN (PyTorch 2.16 CPU) |
| **Uncertainty & Stage 2** | Calibrated per-gene σ; 9 acquisition policies × 10 rounds × 20 genes, 5 mandated seeds |
| **Evaluation** | `ArcInstitute/cell-eval2` **0.22.0**, native — `pds_cosine`, `pds_l1`, `expr_mae`, `de_wilcoxon_*` |
| **Frozen priors** | Gene Ontology (`goa_human.gaf` + `go-basic.obo`, true-path closure) · STRING v12 at score ≥ 700 |

**Runs entirely on CPU. No GPU, no PyTorch Geometric, 7 GB RAM.**

### Feature counts *(the "how many features" answer, as a caption strip)*

| Quantity | Value |
|---|---|
| Ridge / `Geometry` feature matrix | **36** (32 SVD components + 4 row statistics) over 2,057 targets |
| `vcnext` donor-prior rank | **32** |
| GNN node features | **322** = 256 TF-IDF+SVD of GO + 64 spectral + 2 log-degree |
| Output basis | **128** dims (phase\* models) / **64** (GNN) |
| Readout panel | **8,563** genes (K562) · **8,747** (RPE1) |
| Targets | **2,057** (K562) · **2,393** (RPE1) |

### Architecture diagram

**Replaces the template's 5 numbered step-cards**, filling the right ~55% of the slide. The
step labels become the diagram's four stage columns, so the slide does not say the same
thing twice. Generation prompt: see the appendix of the plan file, or the fallback Mermaid
below.

Stage labels, left to right: **Data & Priors → Stage 1 Predictors → Calibration & Scoring →
Decide**, with one heavy amber back-edge labelled `reveal 20 labels → refit` closing the
loop from Acquisition to the model registry, and a padlock on the data→model edge reading
`train_idx only · final_idx blocked`.

---

## SLIDE 5 — FEASIBILITY AND VIABILITY

Section headings: `FEASIBILITY AND VIABILITY` / `FEASIBILITY`
Question line: **"Can we build it in 24 hours, and does the hardest part already work?"**

### Three stats

| Stat | Label |
|---|---|
| **24 h** | prototype build, Stage 1 + Stage 2 + dashboard |
| **₹0** | infrastructure — CPU-only, no GPU, 7 GB RAM, public data |
| **4,450** | CRISPRi targets modelled across two cell lines |

### `STAGE 1: ALREADY BUILT AND MEASURED`

*(The template's forecast-engine chart slot. Chart: PDS-cosine by model, both lines, with
the two mandatory baselines.)*

Chart caption: **`vcnext` · development partition, split seed 20261218, scored by this
repository's own evaluator**

| Model | K562 PDS-cos | RPE1 PDS-cos |
|---|---|---|
| Perturbation-Mean *(mandatory baseline)* | 0.500 | 0.500 |
| Ridge-Linear *(mandatory baseline)* | 0.567 | 0.527 |
| `phase30` | 0.667 | 0.616 |
| **`vcnext` (shipped)** | **0.802** | **0.692** |

**Clears the PDS disqualifier by +0.30 and +0.19 cosine.**
*Source: `docs/SUBMISSION_MODEL_CHOICE.md` and `docs/MODEL_LEADERBOARD.md`.*

Sub-chips, replacing the template's `16% / 23% / 38%` strip:

| Chip | Label |
|---|---|
| **5/5** | split seeds cleared on every shipped gate |
| **0.00e+00** | baseline reproduction difference vs the peer evaluator |
| **114** | tests green (84 peer + 30 vcnext) |

### 24-hour build plan *(timeline, 0 h → 24 h)*

`0 h` Dataset audit — the five measurements that set the architecture
`4 h` Stage 1 predictors + mandatory baselines
`9 h` Deviation gain and per-gene dispersion, gated on 5 seeds
`12 h` Calibrated σ and DEG significance scale
`15 h` Stage 2 loop — 9 policies × 5 seeds vs Uniform Random
`18 h` Biologist triage dashboard, live oracle swap
`21 h` Frozen priors: GO + STRING graph and the GNN ablation
`24 h` Native cell-eval2 scoring, tests, record video

### `RISKS & MITIGATIONS`

**"What could go wrong, and how we handle it"** — every response here is *measured*, not asserted.

| Risk | How we handle it |
|---|---|
| **The paired screen is not on the handbook's approved prior list** | Declared openly, not buried: `docs/VCNEXT_PAIRED_SCREEN.md` §2. The donor-free control is measured (−0.0545 PDS), nine other models sit in the dropdown, and our GNN path uses **only** approved priors |
| **Collapse to the dataset average** (the stated disqualifier) | PDS is the selection metric and 52.9% near-null rows are measured, not assumed; the gate is cleared by +0.30 / +0.19 cosine |
| **Active learning loses to Uniform Random** (the Stage 2 disqualifier) | `phase30` + `hybrid` wins 11 of 12 seed-runs. The shipped default `calibrated_hybrid` **lost** (−0.0116 / −0.0085) and we removed it; one-seed defaults were replaced with the mandated five |
| **A one-split result that does not replicate** | Every shipped lever gated on 5/5 seeds. Two selection rules were caught failing out of sample and fixed: a gain chosen 0.0007 from the MAE boundary, and a blend argmax on a flat curve with a +0.0008 margin |
| **cell-eval2 needs a GPU** | Verified: the CUDA packages are optional extras. All metrics run on CPU at 0.22.0; the only hard gate is Python ≥ 3.11 |
| **Leakage** | `PredictorAdapter` refuses `train_idx` and `final_idx` at query time; the target's own transcript is masked from the donor row; one fixed split seed, `20261218`, recorded in every run |

### `VIABILITY` — "Will it last and scale?"

- Scale path: **Target → Cell line → Screen → Any CRISPRi library.** Adding a line is a
  loader entry, not a rewrite; the dashboard already switches K562 ↔ RPE1 live.
- Model choice is **per rubric block, not global** — Stage 1 and Stage 2 want different
  models, and the app exposes that rather than hiding it.
- Fits the handbook's own SDG framing: **SDG 3** (Good Health and Well-being) and
  **SDG 9** (Industry, Innovation and Infrastructure).

---

## SLIDE 6 — IMPACT AND BENEFITS

Section headings: `IMPACT AND BENEFITS` / `IMPACT`
Question line: **"What changes, and for whom?"**

### `WHO · TODAY · WITH VCNEXT`

| Who | Today | With VCNext |
|---|---|---|
| **Wet lab** | A $6,000 budget of 200 knockdowns spent on an unranked library of 2,057 candidates — a full screen would cost $61,710 | All 2,057 ranked before one well is pipetted; the acquisition order is scored against the mandated 5-seed random baseline, not assumed to beat it |
| **Computational biologist** | Mean-prediction scores a respectable MSE while telling no knockdown from another | **0.80 / 0.69 PDS** against the baseline's 0.500, with the collapse trap measured at 52.9% rather than hand-waved |
| **Biologist triage** | 8,563 numbers per target and no way to know which to believe | Ranked differentially-expressed genes with calibrated confidence — ρ(σ, error) **0.391 / 0.404**, nearly double the next model's 0.209 / 0.295 |
| **Reviewer / judge** | "Trust the model" | Every claim carries a gate, a seed, and a published negative — including the ones that cost us a result |

### Hero stat

> **$61,710**
> what a full K562 essential screen costs at the published lower bound.
> The budget buys **$6,000** of it — **9.7%**. We rank all 2,057 targets first.

*2,057 targets × $30/perturbation, the lower-bound estimate in Huang et al. 2023
(bioRxiv `10.1101/2023.12.12.571389`); 200-query budget from the handbook's Stage 2 spec.
A lower bound, labelled as such — the dashboard lets a lab enter its own rate
(`frontend/src/state/costAssumptions.ts`). RPE1 at the same rate: $71,790.*

### `HOW WE'LL MEASURE IT` (5 chips)

`PDS vs Perturbation-Mean` · `ALC-AUC vs Uniform Random (5 seeds)` · `ρ(σ, error)` ·
`DEG calls vs observed` · `split seeds cleared`

### `BENEFITS` — "What value does it create, by area?"

| Area | Copy |
|---|---|
| **Scientific** | A target that was never screened gets a real predicted profile instead of the library average — including the 189 / 286 off-panel targets that no other model here can represent at all. |
| **Economic** | The budget buys information, not coverage. At $30 a perturbation a full K562 screen is $61,710; the 200-query budget is $6,000 of it. Rank first, pipette second — and the acquisition order is validated against random rather than presumed better than it. |
| **Methodological** | Three ablation arms separate *what the graph is worth* from *what the annotation is worth* — the control most published GNN work on this task omits. |
| **Open science** | Negatives are published alongside positives: the magnitude head, the bilinear model, per-target gain, and Stage 2 for `vcnext` are all recorded as the failures they were. |

### `BENEFIT IN NUMBERS · ONE CELL LINE'S PREDICTION SURFACE`

| Value | Label |
|---|---|
| **2,057** | CRISPRi targets |
| **8,563** | readout genes |
| **200** | wet-lab query budget · $6,000 |
| **17.6 M** | predicted expression values per cell line |

Caption: *targets × readout genes. Every one carries a calibrated σ and a BH-adjusted
significance call — for 9.7% of the cost of running the library.*

---

## SLIDE 7 — PROTOTYPE DEMO & SUBMISSION

### Submission links

| Slot | Value |
|---|---|
| Demo video · 2–3 min | *(placeholder — you fill)* |
| GitHub repository | `https://github.com/LekhNayak/YCCEHackKumbh2026_Boomers` |
| Live prototype | *(placeholder — you fill)* |

### Demo video storyboard · 3 min

| Time | Beat | What is on screen |
|---|---|---|
| `0:00` | The problem | 2,057 candidate knockdowns, a 200-experiment budget, and a model that predicts the average |
| `0:20` | Predict | Prediction Explorer on an unseen K562 target; predicted vs actual Δ-expression |
| `0:50` | Trust it | Uncertainty panel: calibrated σ, ρ 0.391, and the DE calls at BH α = 0.05 |
| `1:20` | Evaluate | `vcnext` vs Perturbation-Mean and Ridge-Linear through native cell-eval2 |
| `1:50` | Acquire | The Lab: 10 rounds × 20 genes, `hybrid` against Uniform Random over 5 seeds |
| `2:20` | Switch | Live oracle swap and K562 → RPE1, mid-session |
| `2:40` | Rigor | The published negatives and the 5-seed gates; close |

### Built in the prototype

`Stage 1: 4 model families + 2 mandatory baselines` · `Calibrated σ and BH DE calls` ·
`Stage 2: 9 policies × 10 rounds × 5 seeds` · `Live oracle swap, K562 ↔ RPE1` ·
`GO + STRING prior graph with ablation`

### Data & references

- **Data:** Replogle et al. (2022), genome-scale Perturb-seq — `K562_essential_normalized_bulk_01.h5ad`, `rpe1_normalized_bulk_01.h5ad`
- **Evaluation:** `ArcInstitute/cell-eval2` 0.22.0 (`pds_cosine`, `pds_l1`, `expr_mae`, `de_wilcoxon_*`)
- **Frozen priors:** Gene Ontology (`goa_human.gaf`, `go-basic.obo`) · STRING v12 (9606)
- **Costing:** Huang et al. 2023, bioRxiv `10.1101/2023.12.12.571389` — $30/perturbation lower bound
- **Prior art, acknowledged:** Luan, Chen, Yu & Yang, bioRxiv `10.64898/2026.10.20.760514v1` (Oct 2026) — cross-background same-target transfer. Our contribution is the calibration, not the transfer.

---

## Appendix — Mermaid fallback for the slide 4 diagram

```mermaid
flowchart LR
  subgraph D["Data & Priors"]
    K["Replogle K562 bulk<br/>2,057 x 8,563"]
    R["Replogle RPE1 bulk<br/>2,393 x 8,747"]
    P["Frozen priors<br/>GO 10,681 terms<br/>STRING v12 16,213 nodes"]
  end
  subgraph M["Stage 1 Predictors"]
    V["vcnext — paired-screen<br/>kernel transfer, rank 32"]
    H["phase30 — panel geometry"]
    G["prior GNN — 2-layer GCN<br/>322 node features"]
    B["Baselines — Mean, Ridge"]
  end
  subgraph C["Calibration & Scoring"]
    A1["Deviation gain +<br/>per-gene dispersion"]
    A2["Calibrated sigma<br/>rho 0.39 / 0.40"]
    A3["Significance z-scale<br/>BH alpha = 0.05"]
    E["cell-eval2 0.22.0"]
  end
  subgraph S["Decide"]
    Q["Acquisition — 9 policies<br/>20 genes x 10 rounds x 5 seeds"]
    U["Biologist triage dashboard<br/>React + FastAPI"]
  end
  K --> V; R --> V; P --> G; K --> H; K --> B
  V --> A1 --> A2 --> A3 --> E --> Q --> U
  Q -.->|"reveal 20 labels -> refit"| M
  classDef data fill:#CFE9E5,stroke:#2F6F68,color:#102A28
  classDef model fill:#D9DCF5,stroke:#3B3F8F,color:#13153D
  classDef cal fill:#E8EAFA,stroke:#5A5FA8,color:#13153D
  classDef dec fill:#F7E3C2,stroke:#9A6B16,color:#3A2704
  class K,R,P data
  class V,H,G,B model
  class A1,A2,A3,E cal
  class Q,U dec
```
