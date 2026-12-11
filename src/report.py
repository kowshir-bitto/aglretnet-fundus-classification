"""Results tables and figures for the paper (CPU only).

Usage (from src/):
    python report.py                                  # reads runs/, writes results/{figures,tables}
    python report.py --runs-dir X --out-dir Y         # writes Y/figures and Y/tables instead
Missing runs are skipped with a note; every table/figure is produced from whatever exists.
"""
import argparse
import json
from pathlib import Path

import plot_style  # noqa: F401  (must be imported before pyplot)
from plot_style import COL_W, OURS_COLOR, PAGE_W, PALETTE, save

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import StandardScaler, label_binarize

import config
from config import CLASSES, DISPLAY_NAMES, SEED, SHORT

OURS = "aglretnet"
CNNS = ["convnextv2_tiny", "inceptionnext_tiny", "mobilenetv4_medium"]
TRANSFORMERS = ["hiera_tiny", "dinov2_vits14"]
GROUPS = [("CNN", CNNS), ("Transformer", TRANSFORMERS), ("Proposed", [OURS])]
COMPARE = CNNS + TRANSFORMERS + [OURS]
MODEL_COLOR = {"convnextv2_tiny": PALETTE[0], "inceptionnext_tiny": PALETTE[1],
               "mobilenetv4_medium": PALETTE[2], "hiera_tiny": PALETTE[4],
               "dinov2_vits14": PALETTE[5], OURS: OURS_COLOR}
ABL_COMPONENTS = ["Global", "Vessel", "AGZ", "GLAF", "CB-Focal"]
ABLATION = [  # (run name, row label, components switched on)
    ("agl_global", "Global branch only", 1),
    ("agl_glaf", "+ Vessel map, AGZ and GLAF", 4),
    (OURS, "+ Class-balanced focal loss", 5),
]
ABBR = [SHORT[c] for c in CLASSES]
CLASS_COLOR = PALETTE[:7] + ["#882255", PALETTE[8]]  # 9 classes; wine instead of black (black = averages)

TABLE_DIR = config.TABLE_DIR


def name(m):
    return DISPLAY_NAMES.get(m, m)


# ---------------------------------------------------------------- loading
def load_runs(runs_dir, names):
    runs = {}
    for m in dict.fromkeys(names):
        d = Path(runs_dir) / m
        r = {}
        if (d / "metrics.json").exists():
            r["metrics"] = json.load(open(d / "metrics.json"))
        if (d / "history.csv").exists():
            r["history"] = pd.read_csv(d / "history.csv")
        if (d / "test_preds.npz").exists():
            z = np.load(d / "test_preds.npz", allow_pickle=True)
            r["preds"] = {k: z[k] for k in z.files}
        if r:
            runs[m] = r
        else:
            print(f"  [skip] no outputs for {m}")
    return runs


def have(runs, key, names):
    return [m for m in names if m in runs and key in runs[m]]


# ---------------------------------------------------------------- LaTeX helpers
def fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if kind == "pct":
        return f"{100 * v:.2f}"
    if kind == "f4":
        return f"{v:.4f}"
    if kind == "f1":
        return f"{v:.1f}"
    if kind == "f2":
        return f"{v:.2f}"
    if kind == "int":
        return f"{int(v)}"
    if kind == "delta":
        return f"{100 * v:+.2f}"
    return str(v)


def tex_escape(s):
    return (str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("–", "--").replace("✓", r"\checkmark"))


def write_tex(path, header, rows, caption, label, colspec, wide=False, best=None, group_rows=None,
              note=None):
    """rows: list of list of str (already formatted). best: {col_idx: set(row_idx)} to bold.
    group_rows: {row_idx: group title} inserted as a spanning row before that row."""
    best = best or {}
    group_rows = group_rows or {}
    env = "table*" if wide else "table"
    ncol = len(header)
    out = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\setlength{\tabcolsep}{4pt}"]
    if wide:
        out.append(r"\resizebox{\textwidth}{!}{%")
    out += [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        if i in group_rows:
            if i > 0:
                out.append(r"\midrule")
            out.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{group_rows[i]}}}}} \\")
        cells = [tex_escape(c) for c in row]
        for j in range(len(cells)):
            if i in best.get(j, ()):
                cells[j] = rf"\textbf{{{cells[j]}}}"
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if wide:
        out.append("}")
    if note:
        out.append(rf"\par\vspace{{2pt}}{{\footnotesize {note}\par}}")
    out.append(rf"\end{{{env}}}")
    path.write_text("\n".join(out) + "\n")
    return path


def best_rows(values, lower=False):
    v = np.array([np.nan if x is None else x for x in values], dtype=float)
    if np.all(np.isnan(v)):
        return set()
    target = np.nanmin(v) if lower else np.nanmax(v)
    return {i for i, x in enumerate(v) if np.isclose(x, target)}


def save_table(df, stem):
    """CSV: columns whose header ends in (%) or (pp) hold fractions -> convert to percent."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.columns:
        if c.endswith("(%)") or c.endswith("(pp)"):
            df[c] = (100 * pd.to_numeric(df[c])).round(2)
        elif df[c].dtype.kind == "f":
            df[c] = df[c].round(4)
    df.to_csv(TABLE_DIR / f"{stem}.csv", index=False)
    return TABLE_DIR / f"{stem}.tex"


# ---------------------------------------------------------------- tables
T4_COLS = [  # (metrics key, header csv, header tex, format, lower-is-better)
    ("accuracy", "Accuracy (%)", "Acc.", "pct", False),
    ("precision_macro", "Precision (%)", "Prec.", "pct", False),
    ("recall_macro", "TPR (%)", "TPR", "pct", False),
    ("specificity_macro", "TNR (%)", "TNR", "pct", False),
    ("fpr_macro", "FPR (%)", "FPR", "pct", True),
    ("fnr_macro", "FNR (%)", "FNR", "pct", True),
    ("error_rate", "Error rate (%)", "ER", "pct", True),
    ("f1_macro", "F1 (%)", "F1", "pct", False),
    ("auc_macro", "AUC", "AUC", "f4", False),
    ("kappa", "Kappa", "$\\kappa$", "f4", False),
    ("mcc", "MCC", "MCC", "f4", False),
    ("params_M", "Params (M)", "Params (M)", "f2", True),
    ("gflops", "GFLOPs", "GFLOPs", "f2", True),
    ("latency_ms", "Latency (ms)", "Lat. (ms)", "f2", True),
]


def add_error_rates(mt):
    """Macro FPR / FNR and overall error rate from the stored confusion matrix."""
    cm = np.asarray(mt["confusion_matrix"], dtype=float)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    out = dict(mt, fpr_macro=float(np.mean(fp / (fp + tn))), fnr_macro=float(np.mean(fn / (fn + tp))),
               error_rate=1 - mt["accuracy"])
    out["per_class"] = {c: dict(mt["per_class"][c], fpr=fp[i] / (fp[i] + tn[i]), fnr=fn[i] / (fn[i] + tp[i]))
                        for i, c in enumerate(CLASSES)}
    return out


def table4(runs):
    models = have(runs, "metrics", COMPARE)
    if not models:
        return print("  [skip] table4: no metrics")
    recs, rows, groups = [], [], {}
    for g, ms in GROUPS:
        for m in ms:
            if m not in models:
                continue
            title = {"CNN": "CNN-based", "Transformer": "Transformer-based", "Proposed": "Proposed"}[g]
            if title not in groups.values():
                groups[len(rows)] = title
            mt = add_error_rates(runs[m]["metrics"])
            rec = {"Group": g, "Model": name(m)}
            rec.update({c[1]: mt.get(c[0]) for c in T4_COLS})
            recs.append(rec)
            rows.append([name(m)] + [fmt(mt.get(c[0]), c[3]) for c in T4_COLS])
    df = pd.DataFrame(recs)
    best = {j + 1: best_rows(df[c[1]].tolist(), c[4]) for j, c in enumerate(T4_COLS)}
    write_tex(save_table(df, "table4_comparison"), ["Model"] + [c[2] for c in T4_COLS], rows,
              "Comparison with state-of-the-art baselines on the test set. All rates are macro-averaged "
              "one-vs-rest percentages: TPR (sensitivity/recall), TNR (specificity), FPR, FNR; ER: overall "
              "error rate (1 $-$ accuracy). Best value per column in bold.", "tab:comparison", "l" + "c" * len(T4_COLS),
              wide=True, best=best, group_rows=groups,
              note="Latency: batch size 1, bfloat16, single GPU. Lower is better for FPR, FNR, ER, Params, GFLOPs "
                   "and latency.")


def table5(runs):
    if OURS not in have(runs, "metrics", [OURS]):
        return print("  [skip] table5: no metrics for ours")
    mt = add_error_rates(runs[OURS]["metrics"])
    pc = mt["per_class"]
    keys = [("precision", "Precision (%)", "Prec."), ("recall", "TPR (%)", "TPR"),
            ("specificity", "TNR (%)", "TNR"), ("fpr", "FPR (%)", "FPR"), ("fnr", "FNR (%)", "FNR"),
            ("f1", "F1 (%)", "F1")]
    recs, rows = [], []
    for c in CLASSES:
        p = pc[c]
        recs.append({"Class": c, "Abbr.": SHORT[c], **{h: p[k] for k, h, _ in keys}, "AUC": p["auc"],
                     "Support": p["support"]})
        rows.append([SHORT[c]] + [fmt(p[k], "pct") for k, _, _ in keys] + [fmt(p["auc"], "f4"),
                                                                        fmt(p["support"], "int")])
    macro = {"precision": mt["precision_macro"], "recall": mt["recall_macro"], "specificity": mt["specificity_macro"],
             "fpr": mt["fpr_macro"], "fnr": mt["fnr_macro"], "f1": mt["f1_macro"]}
    rows.append(["Macro avg."] + [fmt(macro[k], "pct") for k, _, _ in keys] + [fmt(mt["auc_macro"], "f4"),
                fmt(sum(pc[c]["support"] for c in CLASSES), "int")])
    df = pd.DataFrame(recs)
    tex = write_tex(save_table(df, "table5_perclass"),
                    ["Class"] + [t for _, _, t in keys] + ["AUC", "$n$"], rows,
                    f"Per-class one-vs-rest performance (\\%) of {name(OURS).replace(' (Ours)', '')} on the "
                    "test set.", "tab:perclass", "l" + "c" * 8, wide=False)
    # rule above the macro-average row
    txt = Path(tex).read_text().replace("Macro avg.", "\\midrule\nMacro avg.")
    Path(tex).write_text(txt)


def table6(runs):
    present = [(m, lab, k) for m, lab, k in ABLATION if m in have(runs, "metrics", [m])]
    if not present:
        return print("  [skip] table6: no ablation runs")
    recs, rows, prev = [], [], None
    for m, lab, k in present:
        mt = runs[m]["metrics"]
        d = None if prev is None else mt["f1_macro"] - prev
        prev = mt["f1_macro"]
        marks = ["✓" if i < k else "" for i in range(len(ABL_COMPONENTS))]
        rec = {"Variant": lab, "Run": m, **dict(zip(ABL_COMPONENTS, marks)),
               "Accuracy (%)": mt["accuracy"], "F1 (%)": mt["f1_macro"], "AUC": mt["auc_macro"],
               "Params (M)": mt.get("params_M"), "GFLOPs": mt.get("gflops"), "dF1 (pp)": d}
        recs.append(rec)
        rows.append(marks + [fmt(mt["accuracy"], "pct"), fmt(mt["f1_macro"], "pct"), fmt(mt["auc_macro"], "f4"),
                             fmt(mt.get("params_M"), "f2"), fmt(mt.get("gflops"), "f2"),
                             "--" if d is None else fmt(d, "delta")])
    df = pd.DataFrame(recs)
    nc = len(ABL_COMPONENTS)
    best = {nc: best_rows(df["Accuracy (%)"].tolist()), nc + 1: best_rows(df["F1 (%)"].tolist()),
            nc + 2: best_rows(df["AUC"].tolist())}
    write_tex(save_table(df, "table6_ablation"),
              ABL_COMPONENTS + ["Acc. (\\%)", "F1 (\\%)", "AUC", "Params (M)", "GFLOPs", "$\\Delta$F1"],
              rows, "Ablation study of AGL-RetNet components (test set). $\\Delta$F1: change in macro-F1 "
              "(percentage points) relative to the previous row.", "tab:ablation",
              "c" * nc + "|" + "c" * 6, wide=True, best=best,
              note="Global: global backbone branch; Vessel: vessel-map input channel; AGZ: Anatomy-Guided Zoom "
                   "local branch; GLAF: Global--Local Attention Fusion; "
                   "CB-Focal: class-balanced focal loss.")


def table_perclass_all(runs):
    models = have(runs, "metrics", COMPARE)
    if not models:
        return print("  [skip] table_perclass_f1_all")
    recs, rows = [], []
    for m in models:
        pc = runs[m]["metrics"]["per_class"]
        rec = {"Model": name(m), **{SHORT[c]: pc[c]["f1"] for c in CLASSES},
               "Macro": runs[m]["metrics"]["f1_macro"]}
        recs.append(rec)
        rows.append([name(m)] + [fmt(rec[a], "pct") for a in ABBR + ["Macro"]])
    df = pd.DataFrame(recs)
    best = {j + 1: best_rows(df[a].tolist()) for j, a in enumerate(ABBR + ["Macro"])}
    write_tex(save_table(df, "table_perclass_f1_all"), ["Model"] + ABBR + ["Macro"], rows,
              "Per-class F1-score (\\%) of all models on the test set. Best per column in bold.",
              "tab:perclass_f1_all", "l" + "c" * (len(ABBR) + 1), wide=True, best=best)


# ---------------------------------------------------------------- figures
def fig10_confusion(runs):
    if OURS not in have(runs, "metrics", [OURS]):
        return print("  [skip] fig10")
    cm = np.array(runs[OURS]["metrics"]["confusion_matrix"])
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    annot = np.array([[(f"{100 * norm[i, j]:.0f}" if norm[i, j] >= 0.005 else "<1") + f"\n({cm[i, j]})" if cm[i, j] else ""
                       for j in range(len(CLASSES))] for i in range(len(CLASSES))])
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.92))
    sns.heatmap(100 * norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, square=True,
                linewidths=0.3, linecolor="white", cbar_kws={"shrink": 0.8, "label": "Row-normalised (%)"},
                annot_kws={"fontsize": 4.6, "linespacing": 0.9}, xticklabels=ABBR, yticklabels=ABBR, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(length=0)
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.grid(False)
    save(fig, "fig10_confusion")


def fig11_curves(runs):
    if OURS in have(runs, "history", [OURS]):
        h = runs[OURS]["history"]
        best = h.loc[h.val_f1.idxmax(), "epoch"]
        fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.55))
        for ax, (a, b, yl) in zip(axs, [("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Accuracy (%)")]):
            sc = 1 if yl == "Loss" else 100
            ax.plot(h.epoch, sc * h[a], color=PALETTE[0], lw=1.1, label="Training")
            ax.plot(h.epoch, sc * h[b], color=OURS_COLOR, lw=1.1, label="Validation")
            ax.axvline(best, color="0.4", ls=":", lw=0.8)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(yl)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axs[0].set_title("(a) Loss")
        axs[1].set_title("(b) Accuracy")
        axs[1].legend(frameon=False, loc="lower right")
        fig.tight_layout(w_pad=0.8)
        save(fig, "fig11_curves")
    else:
        print("  [skip] fig11: no history for ours")
    models = have(runs, "history", COMPARE)
    if models:
        fig, ax = plt.subplots(figsize=(COL_W, 2.1))
        for m in models:
            h = runs[m]["history"]
            ax.plot(h.epoch, 100 * h.val_f1, color=MODEL_COLOR[m], lw=1.6 if m == OURS else 0.9,
                    ls="-" if m == OURS or m in CNNS else "--", label=name(m), zorder=3 if m == OURS else 2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation macro-F1 (%)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, ncol=2, fontsize=6, loc="lower right")
        fig.tight_layout()
        save(fig, "fig11b_val_f1_all")


def fig12_roc(runs):
    if OURS not in have(runs, "preds", [OURS]):
        return print("  [skip] fig12")
    p = runs[OURS]["preds"]
    y, probs = p["y"], p["probs"]
    Y = label_binarize(y, classes=range(len(CLASSES)))
    grid = np.linspace(0, 1, 1001)
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.85))
    tprs = []
    for c in range(len(CLASSES)):
        fpr, tpr, _ = roc_curve(Y[:, c], probs[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(fpr, tpr, lw=0.9, color=CLASS_COLOR[c], label=f"{ABBR[c]} ({auc(fpr, tpr):.3f})")
    fpr, tpr, _ = roc_curve(Y.ravel(), probs.ravel())
    ax.plot(fpr, tpr, lw=1.4, color="k", ls="--", label=f"Micro-avg ({auc(fpr, tpr):.3f})")
    mt = np.mean(tprs, 0)
    mt[0] = 0
    ax.plot(grid, mt, lw=1.4, color="k", ls="-.", label=f"Macro-avg ({auc(grid, mt):.3f})")
    ax.plot([0, 1], [0, 1], color="0.75", lw=0.6, ls=":")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=5.8, title="Class (AUC)", title_fontsize=6,
              handlelength=1.6)
    # zoomed inset on the top-left corner
    ins = ax.inset_axes([0.17, 0.10, 0.36, 0.45])
    for line in ax.get_lines()[:-1]:
        ins.plot(*line.get_data(), color=line.get_color(), lw=line.get_linewidth() * 0.8, ls=line.get_linestyle())
    ins.set_xlim(0, 0.2)
    ins.set_ylim(0.8, 1.0)
    ins.tick_params(labelsize=5, length=1.5)
    ins.grid(alpha=0.3)
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    save(fig, "fig12_roc")


def fig13_efficiency(runs):
    models = [m for m in have(runs, "metrics", COMPARE)
              if runs[m]["metrics"].get("params_M") is not None]
    if not models:
        return print("  [skip] fig13")
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    x = np.array([runs[m]["metrics"]["params_M"] for m in models])
    yv = np.array([100 * runs[m]["metrics"]["f1_macro"] for m in models])
    g = np.array([runs[m]["metrics"]["gflops"] for m in models])
    s = 450 * g / g.max()
    texts = []
    for m, xi, yi, si, gi in zip(models, x, yv, s, g):
        ours = m == OURS
        ax.scatter(xi, yi, s=si, color=MODEL_COLOR[m], alpha=0.85 if ours else 0.55,
                   edgecolor="k" if ours else "white", lw=0.8 if ours else 0.5, zorder=3 if ours else 2)
        texts.append(ax.annotate(f"{name(m)} ({gi:.1f} G)", (xi, yi), xytext=(0, -np.sqrt(si) / 2 - 2),
                                 textcoords="offset points", ha="center", va="top", fontsize=5.5,
                                 fontweight="bold" if ours else "normal", zorder=4,
                                 color=OURS_COLOR if ours else "0.15",
                                 arrowprops=dict(arrowstyle="-", color="0.5", lw=0.4, shrinkA=0, shrinkB=0)))
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Test macro-F1 (%)")
    xr, yr = np.ptp(x) or 1, np.ptp(yv) or 1
    ax.set_xlim(x.min() - 0.18 * xr, x.max() + 0.18 * xr)
    ax.set_ylim(yv.min() - 0.45 * yr, yv.max() + 0.25 * yr)
    ax.text(0.01, 0.98, "Bubble area $\\propto$ GFLOPs", transform=ax.transAxes, fontsize=6, va="top",
            color="0.35")
    fig.tight_layout()
    repel_labels(fig, texts)
    save(fig, "fig13_efficiency")


def repel_labels(fig, texts, pad=2):
    """Greedy label placement: for each label try below/above/right/left of its bubble and keep the
    first spot that overlaps no already-placed label and stays inside the axes."""
    ax = texts[0].axes
    fig.canvas.draw()
    axbox = ax.get_window_extent()
    dpi_scale = fig.dpi / 72
    bubbles = []  # (cx, cy, r) in display pixels
    for t in texts:
        cx, cy = ax.transData.transform(t.xy)
        bubbles.append((cx, cy, (abs(t.xyann[1]) - pad) * dpi_scale))

    def hits_bubble(bb, own):
        for k, (cx, cy, r) in enumerate(bubbles):
            if k == own:
                continue
            nx, ny = min(max(cx, bb.x0), bb.x1), min(max(cy, bb.y0), bb.y1)
            if np.hypot(nx - cx, ny - cy) < r * 0.9:
                return True
        return False

    placed = []
    order = sorted(range(len(texts)), key=lambda i: -plt.Text.get_window_extent(texts[i]).width)
    rend = fig.canvas.get_renderer()
    for i in order:
        t = texts[i]
        r = abs(t.xyann[1]) - pad  # bubble radius in points (initial offset was -(r + pad))
        cands = []
        for dist in (r + pad, r + pad + 10, r + pad + 22, r + pad + 36):
            for ang in (-90, 90, 0, 180, -45, -135, 45, 135):
                dx, dy = dist * np.cos(np.radians(ang)), dist * np.sin(np.radians(ang))
                ha = "center" if abs(dx) < 1e-6 else ("left" if dx > 0 else "right")
                va = "center" if abs(dy) < 1e-6 else ("bottom" if dy > 0 else "top")
                cands.append(((dx, dy), ha, va))
        best = None
        for n, (off, ha, va) in enumerate(cands):
            t.xyann = off
            t.set_ha(ha)
            t.set_va(va)
            bb = plt.Text.get_window_extent(t, rend).expanded(1.04, 1.1)  # text only, no arrow
            outside = not (bb.x0 >= axbox.x0 - 2 and bb.x1 <= axbox.x1 + 2 and bb.y0 >= axbox.y0 - 2
                           and bb.y1 <= axbox.y1 + 2)
            score = 100 * outside + 10 * sum(bb.overlaps(o) for o in placed) + hits_bubble(bb, i)
            if best is None or score < best[0]:
                best = (score, off, ha, va)
            if score == 0:
                break
        _, off, ha, va = best
        t.xyann = off
        t.set_ha(ha)
        t.set_va(va)
        placed.append(plt.Text.get_window_extent(t, rend))
        if np.hypot(*off) <= r + pad + 1 and t.arrow_patch is not None:
            t.arrow_patch.set_visible(False)  # label touches its own bubble: no leader line needed


def tsne_embed(feats):
    f = StandardScaler().fit_transform(feats)
    if f.shape[1] > 50:
        f = PCA(50, random_state=SEED).fit_transform(f)
    return TSNE(2, perplexity=min(30, (len(f) - 1) / 3), init="pca", random_state=SEED).fit_transform(f)


def fig14_tsne(runs):
    base = [m for m in have(runs, "preds", CNNS + TRANSFORMERS) if "feats" in runs[m]["preds"]
            and "metrics" in runs[m]]
    panels = []
    if base:
        panels.append(max(base, key=lambda m: runs[m]["metrics"]["f1_macro"]))
    if OURS in have(runs, "preds", [OURS]) and "feats" in runs[OURS]["preds"]:
        panels.append(OURS)
    if not panels:
        return print("  [skip] fig14")
    fig, axs = plt.subplots(1, len(panels), figsize=(PAGE_W if len(panels) == 2 else COL_W, 3.1), squeeze=False)
    for k, (ax, m) in enumerate(zip(axs[0], panels)):
        p = runs[m]["preds"]
        e = tsne_embed(p["feats"])
        for c in range(len(CLASSES)):
            sel = p["y"] == c
            ax.scatter(e[sel, 0], e[sel, 1], s=4, color=CLASS_COLOR[c], alpha=0.8, lw=0, label=ABBR[c])
        ax.set_title(f"({'ab'[k]}) {name(m)}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.5)
    handles = [Line2D([], [], marker="o", ls="", color=CLASS_COLOR[c], markersize=4,
                      label=f"{ABBR[c]}: {CLASSES[c]}") for c in range(len(CLASSES))]
    fig.legend(handles=handles, loc="lower center", ncol=5 if len(panels) == 2 else 2, frameon=False,
               fontsize=6, bbox_to_anchor=(0.5, -0.01), columnspacing=1.0, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.08 if len(panels) == 2 else 0.22, 1, 1))
    save(fig, "fig14_tsne")


def fig15_radar(runs):
    models = have(runs, "metrics", COMPARE)
    pick = []
    for grp in (CNNS, TRANSFORMERS):
        cand = [m for m in models if m in grp]
        if cand:
            pick.append(max(cand, key=lambda m: runs[m]["metrics"]["f1_macro"]))
    if OURS in models:
        pick.append(OURS)
    if not pick:
        return print("  [skip] fig15")
    ang = np.linspace(0, 2 * np.pi, len(CLASSES), endpoint=False)
    ang_c = np.r_[ang, ang[:1]]
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95), subplot_kw={"polar": True})
    allv = []
    for m in pick:
        v = np.array([100 * runs[m]["metrics"]["per_class"][c]["f1"] for c in CLASSES])
        allv.append(v)
        v = np.r_[v, v[:1]]
        ours = m == OURS
        ax.plot(ang_c, v, color=MODEL_COLOR[m], lw=1.5 if ours else 1.0, ls="-" if ours else "--",
                marker="o", markersize=2.2, label=name(m))
        ax.fill(ang_c, v, color=MODEL_COLOR[m], alpha=0.15 if ours else 0.05)
    lo = max(0, np.floor((np.min(allv) - 5) / 10) * 10)
    ax.set_ylim(lo, 100)
    ax.set_xticks(ang)
    ax.set_xticklabels(ABBR)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_rlabel_position(90 / len(CLASSES))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=len(pick), fontsize=6,
              handlelength=1.8, columnspacing=1.0)
    save(fig, "fig15_radar")


def fig15b_perclass(runs):
    models = have(runs, "metrics", COMPARE)
    if not models:
        return print("  [skip] fig15b")
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.2))
    w = 0.8 / len(models)
    xs = np.arange(len(CLASSES))
    for k, m in enumerate(models):
        v = [100 * runs[m]["metrics"]["per_class"][c]["f1"] for c in CLASSES]
        ax.bar(xs + (k - (len(models) - 1) / 2) * w, v, w, color=MODEL_COLOR[m], label=name(m),
               edgecolor="k" if m == OURS else "none", lw=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(ABBR)
    lo = min(100 * runs[m]["metrics"]["per_class"][c]["f1"] for m in models for c in CLASSES)
    ax.set_ylim(max(0, np.floor((lo - 5) / 10) * 10), 100)
    ax.set_ylabel("F1-score (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig15b_perclass_f1")


def fig_results(runs):
    """Composite results figure: (a) validation F1 per epoch, (b) F1 vs. size, (c) per-class F1 radar
    (best CNN, best Transformer, ours), (d) per-class F1 of all models. One shared model legend."""
    models = have(runs, "metrics", COMPARE)
    if OURS not in models:
        return print("  [skip] fig_results: no metrics for ours")
    fig = plt.figure(figsize=(PAGE_W, 4.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1.05, 1.05, 0.9],
                          left=0.065, right=0.985, bottom=0.07, top=0.86, hspace=0.55, wspace=0.32)
    ls = lambda m: "-" if m == OURS or m in CNNS else "--"

    ax = fig.add_subplot(gs[0, 0])                                   # (a) training dynamics
    for m in have(runs, "history", COMPARE):
        h = runs[m]["history"]
        ax.plot(h.epoch, 100 * h.val_f1, color=MODEL_COLOR[m], lw=1.6 if m == OURS else 0.9, ls=ls(m),
                zorder=3 if m == OURS else 2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("(a) Validation F1 during training", loc="left")

    ax = fig.add_subplot(gs[0, 1])                                   # (b) accuracy vs. size
    g = np.array([runs[m]["metrics"]["gflops"] for m in models])
    offs = {"inceptionnext_tiny": (-8, 3, "right"), "convnextv2_tiny": (0, -10, "center"),
            OURS: (0, 10, "center"), "mobilenetv4_medium": (0, 8, "center"),
            "dinov2_vits14": (0, 11, "center"), "hiera_tiny": (0, -11, "center")}
    for m, gi in zip(models, g):
        mt, ours = runs[m]["metrics"], m == OURS
        ax.scatter(mt["params_M"], 100 * mt["f1_macro"], s=260 * gi / g.max() + 8, color=MODEL_COLOR[m],
                   alpha=0.85 if ours else 0.6, edgecolor="k" if ours else "white", lw=0.7, zorder=3)
        dx, dy, ha = offs.get(m, (0, 8, "center"))
        ax.annotate(f"{gi:.1f} G", (mt["params_M"], 100 * mt["f1_macro"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=5.8,
                    fontweight="bold" if ours else "normal", color=OURS_COLOR if ours else "0.25")
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.margins(x=0.18, y=0.22)
    ax.set_title("(b) F1 vs. size (area $\\propto$ GFLOPs)", loc="left")

    ax = fig.add_subplot(gs[0, 2], polar=True)                       # (c) per-class radar
    pick = [max([m for m in models if m in grp], key=lambda m: runs[m]["metrics"]["f1_macro"])
            for grp in (CNNS, TRANSFORMERS) if any(m in grp for m in models)] + [OURS]
    ang = np.linspace(0, 2 * np.pi, len(CLASSES), endpoint=False)
    allv = []
    for m in pick:
        v = np.array([100 * runs[m]["metrics"]["per_class"][c]["f1"] for c in CLASSES])
        allv.append(v)
        ours = m == OURS
        ax.plot(np.r_[ang, ang[:1]], np.r_[v, v[:1]], color=MODEL_COLOR[m], lw=1.4 if ours else 0.9,
                ls="-" if ours else "--", marker="o", markersize=1.8)
        ax.fill(np.r_[ang, ang[:1]], np.r_[v, v[:1]], color=MODEL_COLOR[m], alpha=0.14 if ours else 0.04)
    ax.set_ylim(max(0, np.floor((np.min(allv) - 5) / 10) * 10), 100)
    ax.set_xticks(ang)
    ax.set_xticklabels(ABBR, fontsize=6)
    lo_r = ax.get_ylim()[0]
    ax.set_yticks(np.arange(lo_r + 10, 101, 10))
    ax.tick_params(axis="y", labelsize=5)
    ax.tick_params(axis="x", pad=-2)
    ax.set_rlabel_position(360 / len(CLASSES) / 2)
    ax.set_title("(c) Per-class F1 (top models)", loc="center", y=1.10)

    ax = fig.add_subplot(gs[1, :])                                   # (d) per-class F1, all models
    w = 0.8 / len(models)
    xs = np.arange(len(CLASSES))
    for k, m in enumerate(models):
        v = [100 * runs[m]["metrics"]["per_class"][c]["f1"] for c in CLASSES]
        ax.bar(xs + (k - (len(models) - 1) / 2) * w, v, w, color=MODEL_COLOR[m],
               edgecolor="k" if m == OURS else "none", lw=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(ABBR)
    lo = min(100 * runs[m]["metrics"]["per_class"][c]["f1"] for m in models for c in CLASSES)
    ax.set_ylim(max(0, np.floor((lo - 5) / 10) * 10), 100)
    ax.set_ylabel("Test F1-score (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("(d) Per-class F1 of all models", loc="left")

    handles = [Line2D([], [], color=MODEL_COLOR[m], lw=1.6 if m == OURS else 1.0, ls=ls(m), marker="s",
                      markersize=4, label=name(m)) for m in models]
    fig.legend(handles=handles, loc="upper center", ncol=len(models), frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
    save(fig, "fig_results")


def fig_ablation(runs):
    present = [(m, lab) for m, lab, _ in ABLATION if m in have(runs, "metrics", [m])]
    if not present:
        return print("  [skip] fig_ablation")
    v = np.array([100 * runs[m]["metrics"]["f1_macro"] for m, _ in present])
    labels = ["Global", "+Vessel", "+AGZ", "+GLAF", "+CB-Focal"]
    lab = [labels[[a for a, _, _ in ABLATION].index(m)] for m, _ in present]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    cols = [OURS_COLOR if m == OURS else PALETTE[0] for m, _ in present]
    bars = ax.bar(range(len(v)), v, 0.6, color=cols, alpha=0.9)
    for i, (b, val) in enumerate(zip(bars, v)):
        txt = f"{val:.2f}" if i == 0 else f"{val:.2f}\n({val - v[i - 1]:+.2f})"
        ax.text(b.get_x() + b.get_width() / 2, val + 0.15, txt, ha="center", va="bottom", fontsize=5.5,
                linespacing=0.95)
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels(lab)
    span = max(v.max() - v.min(), 1)
    ax.set_ylim(max(0, v.min() - 1.2 * span), v.max() + 0.7 * span)
    ax.set_ylabel("Test macro-F1 (%)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_ablation")


def main():
    global TABLE_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(config.RUNS_DIR))
    ap.add_argument("--out-dir", default=None,
                    help="write to OUT/figures and OUT/tables instead of results/ (for testing)")
    ap.add_argument("--no-tsne", action="store_true", help="skip the (slowest) t-SNE figure")
    args = ap.parse_args()
    if args.out_dir:
        plot_style.FIG_DIR = Path(args.out_dir) / "figures"   # save() reads this module global
        TABLE_DIR = Path(args.out_dir) / "tables"
    names = COMPARE + [m for m, _, _ in ABLATION]
    print(f"Loading runs from {args.runs_dir}")
    runs = load_runs(args.runs_dir, names)
    steps = [table4, table5, table6, table_perclass_all, fig11_curves, fig_results,
             fig13_efficiency, fig15_radar, fig15b_perclass, fig_ablation]
    if not args.no_tsne:
        steps.append(fig14_tsne)
    for f in steps:
        try:
            f(runs)
        except Exception as e:  # keep going so one bad run does not block the rest
            print(f"  [error] {f.__name__}: {type(e).__name__}: {e}")
    print(f"Figures -> {plot_style.FIG_DIR}\nTables  -> {TABLE_DIR}")


if __name__ == "__main__":
    main()
