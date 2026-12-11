"""Post-hoc analysis figures from saved test predictions (CPU only).

  fig_gain_efficiency  (a) per-class F1 gain of the reference model over the best baseline,
                       grouped by the anatomical site of each disease; (b) macro-F1 vs parameters
                       (bubble area = GFLOPs)
  fig_trust            (a) reliability diagram with expected calibration error (ECE);
                       (b) risk-coverage curve: accuracy when low-confidence cases are referred
  table_calibration    ECE, MCE, Brier score, NLL, AURC and coverage at 95 % accuracy per model

Usage (from src/): python fig_analysis.py [--ref aglretnet] [--runs-dir ..] [--out-dir ..]
"""
import argparse
from pathlib import Path

import plot_style
from plot_style import COL_W, OURS_COLOR, PAGE_W, PALETTE, save

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import f1_score

import config
import report
from config import CLASSES, SHORT
from report import COMPARE, MODEL_COLOR, name

K = len(CLASSES)
# Where each disease mainly shows on the fundus (drives the AGZ story)
SITE = {"Glaucoma": "Optic disc", "Disc Edema": "Optic disc",
        "Central Serous Chorioretinopathy": "Macula", "Macular Scar": "Macula",
        "Diabetic Retinopathy": "Diffuse / peripheral", "Retinal Detachment": "Diffuse / peripheral",
        "Retinitis Pigmentosa": "Diffuse / peripheral", "Myopia": "Diffuse / peripheral",
        "Healthy": "Normal"}
SITE_COLOR = {"Optic disc": PALETTE[0], "Macula": PALETTE[1], "Diffuse / peripheral": PALETTE[2],
              "Normal": PALETTE[8]}


# Bubble-label offsets (points) for models that sit close together in the efficiency plot
LABEL_OFFSET = {"inceptionnext_tiny": (-10, 4, "right"), "convnextv2_tiny": (0, -11, "center"),
                "aglretnet": (0, 11, "center"), "mobilenetv4_medium": (0, 8, "center"),
                "dinov2_vits14": (0, 11, "center"), "hiera_tiny": (0, 10, "center")}


# ---------------------------------------------------------------- metrics
def calibration(y, probs, n_bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    acc_b, conf_b, n_b = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for b in range(n_bins):
        m = bins == b
        n_b[b] = m.sum()
        if m.any():
            acc_b[b], conf_b[b] = correct[m].mean(), conf[m].mean()
    gap = np.abs(acc_b - conf_b)
    onehot = np.eye(K)[y]
    return dict(acc=acc_b, conf=conf_b, n=n_b, edges=edges,
                ece=float((n_b / len(y) * gap).sum()), mce=float(gap[n_b > 0].max()),
                brier=float(((probs - onehot) ** 2).sum(1).mean()),
                nll=float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean()))


def risk_coverage(y, probs):
    """Accuracy of the retained cases when the least confident ones are referred."""
    order = np.argsort(-probs.max(1))
    correct = (probs.argmax(1) == y)[order].astype(float)
    n = np.arange(1, len(y) + 1)
    acc = np.cumsum(correct) / n
    cov = n / len(y)
    aurc = float(np.mean(1 - acc))  # area under the risk-coverage curve (lower is better)
    ok = cov[acc >= 0.95]
    return cov, acc, aurc, float(ok.max()) if len(ok) else 0.0


# ---------------------------------------------------------------- figures
def fig_gain_efficiency(runs, P, y, ref, base):
    f1 = lambda p: f1_score(y, p.argmax(1), average=None, labels=range(K), zero_division=0)
    gain = 100 * (f1(P[ref]) - f1(P[base]))
    order = sorted(range(K), key=lambda i: (list(SITE_COLOR).index(SITE[CLASSES[i]]), -gain[i]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_W, 2.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    yy = np.arange(K)[::-1]
    ax1.barh(yy, gain[order], color=[SITE_COLOR[SITE[CLASSES[i]]] for i in order], height=0.65)
    ax1.set_yticks(yy, [SHORT[CLASSES[i]] for i in order])
    ax1.axvline(0, color="k", lw=0.8)
    for y_, g in zip(yy, gain[order]):
        ax1.text(g + (0.3 if g >= 0 else -0.3), y_, f"{g:+.1f}", va="center", ha="left" if g >= 0 else "right",
                 fontsize=6.5)
    lim = max(1.0, np.abs(gain).max()) * 1.35
    ax1.set_xlim(-lim, lim)
    ax1.set_xlabel(f"F1 gain over {name(base)} (pp)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(handles=[Patch(color=c, label=s) for s, c in SITE_COLOR.items()], frameon=False,
               fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3), handlelength=1,
               columnspacing=0.8)
    ax1.set_title("(a) Per-class gain", loc="left")

    models = [m for m in COMPARE if m in runs and "metrics" in runs[m]]
    for m in models:
        mt = runs[m]["metrics"]
        ours = m == ref
        ax2.scatter(mt["params_M"], 100 * mt["f1_macro"], s=12 * mt["gflops"] + 10,
                    color=MODEL_COLOR.get(m, PALETTE[7]), alpha=0.85 if ours else 0.6,
                    edgecolor="k" if ours else "none", lw=0.8, zorder=3)
        dx, dy, ha = LABEL_OFFSET.get(m, (0, 7, "center"))
        ax2.annotate(name(m), (mt["params_M"], 100 * mt["f1_macro"]), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center", fontsize=6.5, fontweight="bold" if ours else "normal")
    ax2.set_xlabel("Parameters (M)")
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.margins(x=0.15, y=0.25)
    ax2.set_title("(b) Accuracy vs. model size (bubble area $\\propto$ GFLOPs)", loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_gain_efficiency")
    return dict(zip([SHORT[c] for c in CLASSES], gain.round(2)))


def fig_trust(P, y, models, ref):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_W, 2.2))
    rows = []
    ax1.plot([0, 1], [0, 1], ls="--", color="k", lw=0.8, label="Perfect calibration")
    for m in models:
        c = calibration(y, P[m])
        cov, acc, aurc, cov95 = risk_coverage(y, P[m])
        rows.append({"Model": name(m), "ECE (%)": c["ece"], "MCE (%)": c["mce"], "Brier": c["brier"],
                     "NLL": c["nll"], "AURC": aurc, "Coverage at 95% acc. (%)": cov95})
        ours = m == ref
        kw = dict(color=OURS_COLOR if ours else MODEL_COLOR.get(m, PALETTE[7]), lw=1.8 if ours else 1.0,
                  zorder=3 if ours else 2)
        keep = c["n"] >= 5  # bins with very few images give unstable accuracy estimates
        ax1.plot(c["conf"][keep], c["acc"][keep], marker="o", ms=2.5, label=f"{name(m)} (ECE {100 * c['ece']:.1f}%)",
                 **kw)
        ax2.plot(100 * cov, 100 * acc, label=name(m), **kw)
    ax1.set_xlabel("Confidence")
    ax1.set_ylabel("Accuracy")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.legend(frameon=False, fontsize=6, loc="upper left")
    ax1.set_title("(a) Reliability diagram", loc="left")
    ax2.axhline(95, color="k", ls=":", lw=0.8)
    ax2.set_xlabel("Coverage: cases decided automatically (%)")
    ax2.set_ylabel("Accuracy on retained cases (%)")
    ax2.set_xlim(20, 100)
    lo = min(100 * risk_coverage(y, P[m])[1][-1] for m in models)
    ax2.set_ylim(np.floor(lo) - 2, 100.5)
    ax2.legend(frameon=False, fontsize=6, loc="lower left")
    ax2.set_title("(b) Risk–coverage (low-confidence cases referred)", loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_trust")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=report.OURS)
    ap.add_argument("--runs-dir", default=str(config.RUNS_DIR))
    ap.add_argument("--out-dir", default=None, help="write figures/ and tables/ here instead of results/")
    args = ap.parse_args()
    tdir = config.TABLE_DIR
    if args.out_dir:
        plot_style.FIG_DIR = Path(args.out_dir) / "figures"
        tdir = Path(args.out_dir) / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    runs = report.load_runs(args.runs_dir, list(dict.fromkeys(COMPARE + [args.ref])))
    models = report.have(runs, "preds", list(dict.fromkeys(COMPARE + [args.ref])))
    if args.ref not in models:
        return print(f"no predictions for reference model {args.ref}")
    ref_ids = runs[args.ref]["preds"]["ids"].astype(str)
    y = runs[args.ref]["preds"]["y"].astype(int)
    P = {}
    for m in models:
        p = runs[m]["preds"]
        order = pd.Series(np.arange(len(p["ids"])), index=p["ids"].astype(str)).loc[ref_ids].values
        P[m] = p["probs"][order]

    baselines = [m for m in models if m != args.ref]
    f1s = {m: f1_score(y, P[m].argmax(1), average="macro") for m in baselines}
    if baselines:
        best = max(f1s, key=f1s.get)
        gain = fig_gain_efficiency(runs, P, y, args.ref, best)
        print(f"per-class F1 gain over {best}: {gain}")
    # Calibration plot: reference + best CNN + best Transformer (keeps the panel readable)
    picks = [args.ref]
    for group in (report.CNNS, report.TRANSFORMERS):
        cand = [m for m in group if m in f1s]
        if cand:
            picks.append(max(cand, key=f1s.get))
    fig_trust(P, y, picks, args.ref)
    cal = pd.DataFrame([dict(Model=name(m), **{k: v for k, v in zip(
        ["ECE (%)", "MCE (%)", "Brier", "NLL"],
        [calibration(y, P[m])[k] for k in ("ece", "mce", "brier", "nll")])},
        **dict(zip(["AURC", "Coverage at 95% acc. (%)"], risk_coverage(y, P[m])[2:])))
        for m in models])
    for c in ["ECE (%)", "MCE (%)", "Coverage at 95% acc. (%)"]:
        cal[c] = (100 * cal[c]).round(2)
    cal.round(4).to_csv(tdir / "table_calibration.csv", index=False)
    print(cal.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
