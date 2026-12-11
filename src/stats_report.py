"""Statistical significance tests (CPU only). Error rates (TPR/TNR/FPR/FNR/ER) live in
report.py's comparison and per-class tables.

Computed post hoc from runs/<model>/test_preds.npz, so no retraining is needed.
  table8_ci             accuracy, macro-F1 and macro-AUC with 95% bootstrap CIs
  table9_significance   reference vs each baseline: McNemar test + paired bootstrap on dF1, dAUC

Usage (from src/): python stats_report.py [--ref aglretnet] [--runs-dir ..] [--out-dir ..] [--n-boot 1000]
"""
import argparse
from pathlib import Path

import plot_style
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import f1_score, roc_auc_score

import config
import report
from config import CLASSES, SEED
from report import COMPARE, best_rows, name, write_tex

K = len(CLASSES)


# ---------------------------------------------------------------- metrics
def macro_auc(y, probs):
    return np.mean([roc_auc_score(y == c, probs[:, c]) for c in range(K) if 0 < (y == c).sum() < len(y)])


def score(y, probs):
    pred = probs.argmax(1)
    return np.array([(pred == y).mean(), f1_score(y, pred, average="macro", labels=range(K), zero_division=0),
                     macro_auc(y, probs)])


def bootstrap(y, probs_list, n_boot, seed=SEED):
    """Stratified bootstrap of the test set; returns n_boot x len(probs_list) x 3 (acc, f1, auc)."""
    rng = np.random.default_rng(seed)
    by_class = [np.nonzero(y == c)[0] for c in range(K)]
    out = np.empty((n_boot, len(probs_list), 3))
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in by_class])
        for m, p in enumerate(probs_list):
            out[b, m] = score(y[idx], p[idx])
    return out


def mcnemar(y, pred_a, pred_b):
    """McNemar test on discordant pairs: exact binomial if b + c < 25, else chi-square with continuity."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    if b + c == 0:
        return b, c, 0.0, 1.0
    if b + c < 25:
        return b, c, np.nan, binomtest(b, b + c, 0.5).pvalue
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, stat, chi2.sf(stat, 1)


def boot_p(delta):
    """Two-sided bootstrap p-value for H0: delta = 0."""
    return min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean()))


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=report.OURS, help="reference model compared against the others")
    ap.add_argument("--runs-dir", default=str(config.RUNS_DIR))
    ap.add_argument("--out-dir", default=None, help="write figures/ and tables/ here instead of results/")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    if args.out_dir:
        out = Path(args.out_dir)
        config.FIG_DIR = plot_style.FIG_DIR = out / "figures"
        report.TABLE_DIR = out / "tables"
    tdir = report.TABLE_DIR
    tdir.mkdir(parents=True, exist_ok=True)

    names = list(dict.fromkeys(COMPARE + [args.ref]))
    runs = report.load_runs(args.runs_dir, names)
    models = report.have(runs, "preds", names)
    if not models:
        print("no test predictions found")
        return
    # Align every model on the reference test ids
    ref_ids = runs[models[0]]["preds"]["ids"].astype(str)
    y = runs[models[0]]["preds"]["y"].astype(int)
    P = {}
    for m in models:
        p = runs[m]["preds"]
        order = pd.Series(np.arange(len(p["ids"])), index=p["ids"].astype(str)).loc[ref_ids].values
        assert (p["y"][order] == y).all(), f"label mismatch for {m}"
        P[m] = p["probs"][order]

    ref = args.ref if args.ref in P else None

    # ---- Bootstrap (shared resamples across models -> paired comparison)
    print(f"bootstrap x{args.n_boot} over {len(models)} models ...")
    B = bootstrap(y, [P[m] for m in models], args.n_boot)
    point = np.array([score(y, P[m]) for m in models])
    lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
    ci = pd.DataFrame({"Model": [name(m) for m in models],
                       **{f"{k} (%)": point[:, j] for j, k in enumerate(["Accuracy", "F1"])},
                       **{f"{k} CI low (%)": lo[:, j] for j, k in enumerate(["Accuracy", "F1"])},
                       **{f"{k} CI high (%)": hi[:, j] for j, k in enumerate(["Accuracy", "F1"])},
                       "AUC": point[:, 2], "AUC CI low": lo[:, 2], "AUC CI high": hi[:, 2]})
    report.save_table(ci, "table8_ci")
    cell = lambda i, j, pct: (f"{100 * point[i, j]:.2f} [{100 * lo[i, j]:.2f}, {100 * hi[i, j]:.2f}]" if pct
                              else f"{point[i, j]:.4f} [{lo[i, j]:.4f}, {hi[i, j]:.4f}]")
    write_tex(tdir / "table8_ci.tex", ["Model", "Accuracy (\\%)", "Macro-F1 (\\%)", "Macro-AUC"],
              [[name(m), cell(i, 0, True), cell(i, 1, True), cell(i, 2, False)] for i, m in enumerate(models)],
              f"Test-set performance with 95\\% confidence intervals from {args.n_boot} stratified "
              "bootstrap resamples.", "tab:ci", "lccc",
              best={j + 1: best_rows(point[:, j].tolist()) for j in range(3)})

    # ---- Table 9: significance of the reference model vs each other model
    if not ref:
        print(f"[skip] significance tests: no predictions for reference {args.ref}")
        return
    ri = models.index(ref)
    sig, forest = [], []
    for i, m in enumerate(models):
        if m == ref:
            continue
        b, c, stat, p_mc = mcnemar(y, P[ref].argmax(1), P[m].argmax(1))
        d = B[:, ri] - B[:, i]                                   # paired deltas, n_boot x 3
        dpt = point[ri] - point[i]
        dlo, dhi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
        sig.append(dict(Model=name(m), b=b, c=c, chi2=stat, p_mcnemar=p_mc,
                        dAcc=dpt[0], dF1=dpt[1], dF1_lo=dlo[1], dF1_hi=dhi[1], p_F1=boot_p(d[:, 1]),
                        dAUC=dpt[2], dAUC_lo=dlo[2], dAUC_hi=dhi[2], p_AUC=boot_p(d[:, 2])))
        forest.append((name(m), dpt, dlo, dhi))
    sg = pd.DataFrame(sig)
    sg.round(4).to_csv(tdir / "table9_significance.csv", index=False)
    star = lambda p: "$^{*}$" if p < 0.05 else ""
    write_tex(tdir / "table9_significance.tex",
              ["vs.", "$n_{01}$", "$n_{10}$", "McNemar $p$", "$\\Delta$F1 (pp) [95\\% CI]", "$p$",
               "$\\Delta$AUC [95\\% CI]", "$p$"],
              [[r.Model, str(r.b), str(r.c), fmt_p(r.p_mcnemar) + star(r.p_mcnemar),
                f"{100 * r.dF1:+.2f} [{100 * r.dF1_lo:+.2f}, {100 * r.dF1_hi:+.2f}]", fmt_p(r.p_F1) + star(r.p_F1),
                f"{r.dAUC:+.4f} [{r.dAUC_lo:+.4f}, {r.dAUC_hi:+.4f}]", fmt_p(r.p_AUC) + star(r.p_AUC)]
               for r in sg.itertuples()],
              f"Statistical comparison of {tex_name(ref)} against each model on the test set. "
              "$n_{01}$/$n_{10}$: images only the proposed / only the other model classifies correctly "
              "(McNemar's test; exact binomial when $n_{01}+n_{10}<25$). $\\Delta$: proposed minus other, "
              f"with paired stratified bootstrap ({args.n_boot} resamples) CIs and two-sided $p$-values. "
              "$^{*}$\\,$p<0.05$.", "tab:significance", "lccccccc", wide=True)
    print(sg.round(4).to_string(index=False))

    print("done")


def tex_name(m):
    return name(m).replace("(Ours)", "").strip()


if __name__ == "__main__":
    main()
