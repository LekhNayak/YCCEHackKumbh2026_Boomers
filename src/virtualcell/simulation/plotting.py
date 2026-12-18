"""Headless live learning curve, optional local HTML refresh. Requires no server."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from ..acquisition import replay_auc

METRICS = ("pds", "mae", "des_surrogate", "delta_pearson_degs")
LABELS = ("Cosine PDS", "Mean absolute error", "Sign agreement proxy", "Delta Pearson proxy")


def _render(curves, metric, title, mode):
    if metric not in METRICS or mode not in ("live", "replay"):
        raise ValueError("Unknown metric or mode")
    series = {k: np.array([row[metric] for row in rows], dtype=float)
              for k, rows in curves.items()}
    selected = series["selected"]
    x = np.arange(len(selected))
    random = np.stack([v for k, v in series.items() if k.startswith("random:")])
    baseline = random.mean(0)
    gain = selected - baseline
    navy, teal, grey, red = "#112d48", "#007d78", "#53677b", "#bd4e32"
    fig = Figure(figsize=(9.6, 6.4), dpi=125, facecolor="white")
    a, b = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(left=.105, right=.965, top=.78, bottom=.135, hspace=.24)
    fig.text(.055, .928, mode.upper(), color="white", fontsize=10, weight="bold",
             bbox=dict(boxstyle="round,pad=.4", facecolor=teal if mode == "live" else grey, lw=0))
    fig.text(.17, .927, title or LABELS[METRICS.index(metric)], fontsize=14, weight="bold", color=navy)
    status = f"Round {x[-1]} of 10    /    {300+20*x[-1]} labels"
    if x[-1] == 10 and np.isfinite(gain).all():
        status += (f"       ALC-AUC    Selected {replay_auc(selected):.5f}     "
                   f"Random {replay_auc(baseline):.5f}     Gap {replay_auc(gain):+.5f}")
    fig.text(.055, .862, status, fontsize=10.5, color=grey)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(11))
        ax.set_xlim(-.28, 10.28)
        ax.tick_params(length=0, pad=7, colors=grey, labelsize=9)
        ax.grid(axis="y", color="#e2eaf0", lw=.8)
        ax.set_axisbelow(True)
    a.set_ylabel(LABELS[METRICS.index(metric)], color=navy, labelpad=10)
    a.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    for r in random:
        a.plot(x, r, color="#d1dae3", lw=.9)
    a.plot(x, baseline, color=grey, marker="s", ms=4, lw=1.8, label=f"Random (n={len(random)})")
    a.plot(x, series["ridge"], color="#9271b5", marker=".", lw=1.8, ls="--", label="Ridge-Linear")
    a.plot(x, series["mean"], color="#a47122", marker=".", lw=1.5, ls=":", label="Perturbation-Mean")
    a.plot(x, selected, color=teal, lw=2.4, marker="o", ms=5, label="Selected policy")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=4, frameon=False,
             fontsize=9, borderaxespad=0)
    b.axhline(0, color=grey, lw=1)
    better = gain <= 0 if metric == "mae" else gain >= 0
    b.bar(x, gain, width=.58, color=np.where(better, teal, red))
    span = max(.0001, max((abs(y) for y in gain if np.isfinite(y)), default=.0)*1.2)
    b.set_ylim(-span, span)
    b.yaxis.set_major_formatter(FormatStrFormatter("%+.4f"))
    b.set_ylabel("Gap vs Random", color=navy, labelpad=7)
    b.set_xlabel("Acquisition round     /     Round 0 is excluded from ALC-AUC", color=grey, labelpad=10)
    buf = BytesIO()
    fig.savefig(buf, format="png")
    fig.clear()
    return buf.getvalue()


def _publish(path, payload):
    # Readers may refresh in the middle of a round. Publish only complete frames.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(payload)
    source = Path(tmp.name)
    try:
        source.replace(path)
    finally:
        source.unlink(missing_ok=True)


def plot_learning_curves(curves: dict, path=None, *, metric="pds", title="", mode="live",
                         view=None) -> Path:
    """Write a PNG and/or an offline self-refreshing HTML chart."""
    if path is None and view is None:
        raise ValueError("Supply a plot file or an HTML view")
    png = _render(curves, metric, title, mode)
    if path is not None:
        _publish(path, png)
    if view is not None:
        refresh = ('<meta http-equiv="refresh" content="2">'
                   if mode == "live" and len(curves["selected"]) < 11 else "")
        html = f"""<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MED-01 | {mode.upper()} learning curve</title>
<style>body{{margin:0;background:#edf2f6;min-height:100vh;display:grid;place-items:center}}
img{{display:block;max-width:min(100%,1200px);max-height:98vh}}</style>
<img alt="Learning curve and gap against uniform random acquisition"
src="data:image/png;base64,{base64.b64encode(png).decode('ascii')}"></html>"""
        _publish(view, html.encode())
    return Path(path if path is not None else view)
