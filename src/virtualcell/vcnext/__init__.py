"""Paired-screen transfer model (`vcnext`), contributed as a Stage 1 inference model.

The idea: when predicting an unseen CRISPRi knockdown in one cell line, read that same
gene's MEASURED response in the other Replogle screen and use it as a frozen prior.  2,055
of K562's 2,057 targets were also screened in RPE1 over a shared 7,226-gene panel, so the
prior is available for almost every target, and it is a measurement rather than an
annotation.

Prior art, stated plainly: this is convergent with Luan, Chen, Yu & Yang (bioRxiv
10.64898/2026.10.20.760514v1, Oct 2026), who transfer same-target responses from another
cell background without annotation graphs.  It is not claimed as novel.

The model never reads the recipient line's label for the target it is scoring; the donor
side is aligned by gene identity only, with each target's own transcript masked.
"""
from .serve import VERSION, GAIN, WEIGHTS, build_vcnext_model     # noqa: F401
