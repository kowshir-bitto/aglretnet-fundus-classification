"""Explainability figures (GPU).

fig16_xai   : [Original | Grad-CAM | Grad-CAM++ | Score-CAM | LIME | AGZ map + boxes] (rows) x
              one correctly classified, most confident test image per class (columns; title =
              class abbreviation, confidence below; * = no correct prediction, best-scored image).
fig17_errors: the three most confident misclassifications with Grad-CAM for the predicted and
              the true class.

Usage (from src/):
    python xai.py                                   # AGL-RetNet, runs/ -> results/figures
    python xai.py --model convnextv2_tiny           # a CNN baseline (no AGZ column)
    python xai.py --runs-dir X --out-dir Y          # testing: write Y/figures instead
Options: --lime-samples 500  --score-batch 16  --skip score_cam lime  --suffix _convnext
"""
import argparse
import time
from pathlib import Path

import plot_style  # noqa: F401  (must be imported before pyplot)
from plot_style import COL_W, OURS_COLOR, PAGE_W, save

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from matplotlib.patches import Rectangle
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from skimage.segmentation import mark_boundaries

import config
from config import CLASSES, DISPLAY_NAMES, SEED, SHORT
from data import MEAN, STD, FundusDataset, load_split
from models import build_model

DISP = 384  # pixel side used for display (keeps the PDF light)
METHODS = ["original", "gradcam", "gradcampp", "score_cam", "lime", "agz"]
TITLES = {"original": "Original", "gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++",
          "score_cam": "Score-CAM", "lime": "LIME", "agz": "AGZ attention"}
ROW_TITLES = {**TITLES, "agz": "AGZ map + boxes"}


# ---------------------------------------------------------------- model helpers
def cam_target_layer(model):
    if hasattr(model, "global_feat"):
        return model.global_feat
    net = getattr(model, "net", None)
    if net is not None and hasattr(net, "stages"):      # ConvNeXt(V2), InceptionNeXt
        return net.stages[-1]
    if net is not None and hasattr(net, "blocks") and hasattr(net, "conv_stem"):  # MobileNetV4
        return net.blocks[-1]
    raise NotImplementedError(f"no CAM target layer known for {type(model).__name__} "
                              "(transformer CAMs are not supported)")


def has_agz(model, x):
    """True when the model exposes a working attention_map / zoom_boxes (zoom variants)."""
    if not (hasattr(model, "attention_map") and hasattr(model, "zoom_boxes")):
        return False
    try:
        model.attention_map(x[:1])
        model.zoom_boxes(x[:1])
        return True
    except Exception as e:  # e.g. non-zoom ablation variants raise
        print(f"  AGZ column disabled: {e}")
        return False


def to_rgb(x):
    """Normalised C x H x W tensor -> de-normalised H x W x 3 float RGB in [0, 1]."""
    rgb = x[:3].cpu() * STD[:3] + MEAN[:3]
    return rgb.clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)


def small(img):
    return cv2.resize(img, (DISP, DISP), interpolation=cv2.INTER_AREA)


def overlay(rgb, heat):
    heat = cv2.resize(heat.astype(np.float32), rgb.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
    heat = (heat - heat.min()) / max(heat.max() - heat.min(), 1e-8)
    return show_cam_on_image(rgb, heat, use_rgb=True, image_weight=0.55)


# ---------------------------------------------------------------- explainers
class Explainer:
    def __init__(self, model, device, lime_samples, lime_batch, score_batch):
        self.model, self.device = model, device
        layer = [cam_target_layer(model)]
        self.cams = {"gradcam": GradCAM(model, layer), "gradcampp": GradCAMPlusPlus(model, layer),
                     "score_cam": ScoreCAM(model, layer)}
        self.cams["score_cam"].batch_size = score_batch
        self.lime_samples, self.lime_batch = lime_samples, lime_batch
        self.lime = lime_image.LimeImageExplainer(random_state=SEED)
        self.segmenter = SegmentationAlgorithm("slic", n_segments=60, compactness=10, sigma=1,
                                               start_label=0)

    def cam(self, kind, x, c):
        inp = x[None].to(self.device).requires_grad_(kind != "score_cam")  # params are frozen
        return self.cams[kind](input_tensor=inp, targets=[ClassifierOutputTarget(c)])[0]

    @torch.no_grad()
    def probs(self, x):
        return self.model(x.to(self.device)).float().softmax(1).cpu().numpy()

    def lime_explain(self, x, c):
        """Perturb the RGB image only; the vessel channel (if any) stays fixed from the original."""
        rgb = to_rgb(x).astype(np.float64)
        extra = x[3:].to(self.device)  # already normalised vessel channel, or empty
        mean, std = MEAN[:3].to(self.device), STD[:3].to(self.device)

        @torch.no_grad()
        def classifier_fn(imgs):
            t = torch.from_numpy(np.ascontiguousarray(imgs)).float().to(self.device).permute(0, 3, 1, 2)
            t = (t - mean) / std
            if extra.numel():
                t = torch.cat([t, extra[None].expand(len(t), -1, -1, -1)], 1)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = self.model(t)
            return out.float().softmax(1).cpu().numpy()

        exp = self.lime.explain_instance(rgb, classifier_fn, labels=(c,), top_labels=None, hide_color=None,
                                         num_samples=self.lime_samples, batch_size=self.lime_batch,
                                         segmentation_fn=self.segmenter, random_seed=SEED)
        seg, weights = exp.segments, dict(exp.local_exp[c])
        heat = np.zeros(seg.shape, np.float32)
        for s, w in weights.items():
            heat[seg == s] = max(w, 0.0)
        top = [s for s, w in sorted(weights.items(), key=lambda kv: -kv[1])[:5] if w > 0]
        return heat, np.isin(seg, top), seg


def lime_panel(rgb, heat, top_mask):
    img = overlay(rgb, heat).astype(np.float32) / 255.0
    return mark_boundaries(img, top_mask.astype(int), color=(1, 1, 0), mode="thick")


# ---------------------------------------------------------------- selection
def select_examples(probs, y):
    pred = probs.argmax(1)
    picks = {}
    for c in range(len(CLASSES)):
        ok = np.nonzero((y == c) & (pred == c))[0]
        if len(ok):
            picks[c] = (ok[probs[ok, c].argmax()], True)
        elif (y == c).any():
            idx = np.nonzero(y == c)[0]
            picks[c] = (idx[probs[idx, c].argmax()], False)
            print(f"  note: no correct test prediction for {CLASSES[c]}; using its best-scored image")
    return picks


def select_errors(probs, y, n=3):
    pred = probs.argmax(1)
    wrong = np.nonzero(pred != y)[0]
    wrong = wrong[np.argsort(-probs[wrong].max(1))]
    out, seen = [], set()
    for i in wrong:  # prefer distinct true classes
        if y[i] not in seen:
            out.append(i)
            seen.add(y[i])
        if len(out) == n:
            return out
    return (out + [i for i in wrong if i not in out])[:n]


# ---------------------------------------------------------------- figures
def style_cell(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_xai(ex, ds, rows, use_agz, skip, model, name, probs_saved):
    """Transposed grid: one row per explanation method, one column per class."""
    meths = [m for m in METHODS if m not in skip and (m != "agz" or use_agz)]
    label_w, title_h = 0.16, 0.26           # inches reserved for row labels / column titles
    cell = (PAGE_W - label_w) / len(rows)
    gap = 0.02                              # inter-cell gap (fraction of the cell)
    fig_h = cell * len(meths) + title_h
    fig, axs = plt.subplots(len(meths), len(rows), figsize=(PAGE_W, fig_h), squeeze=False,
                            gridspec_kw=dict(wspace=gap, hspace=gap, left=label_w / PAGE_W, right=1.0,
                                             bottom=0.0, top=1 - title_h / fig_h))
    for k, (c, i, correct) in enumerate(rows):
        t0 = time.time()
        x = ds[i][0]
        rgb = to_rgb(x)
        p = probs_saved[i]
        for r, m in enumerate(meths):
            ax = axs[r, k]
            style_cell(ax)
            if m == "original":
                img = rgb
            elif m in ("gradcam", "gradcampp", "score_cam"):
                img = overlay(rgb, ex.cam(m, x, c))
            elif m == "lime":
                heat, top, _ = ex.lime_explain(x, c)
                img = lime_panel(rgb, heat, top)
            else:  # agz
                xb = x[None].to(ex.device)
                att = model.attention_map(xb)[0].float().cpu().numpy()
                boxes = model.zoom_boxes(xb)[0].float().cpu().numpy()
                img = overlay(rgb, att)
                for b, (x1, y1, x2, y2) in enumerate(boxes):
                    ax.add_patch(Rectangle((x1 * DISP, y1 * DISP), (x2 - x1) * DISP, (y2 - y1) * DISP,
                                           fill=False, ec="white", lw=0.7, ls="-"))
                    ax.text(x1 * DISP + 8, y1 * DISP + 8, str(b + 1), color="white", fontsize=4.5,
                            ha="left", va="top", fontweight="bold")
            ax.imshow(small(np.asarray(img)), interpolation="lanczos")
            ax.set_xlim(0, DISP)
            ax.set_ylim(DISP, 0)
            if k == 0:
                ax.set_ylabel(ROW_TITLES[m], fontsize=7, labelpad=2)
        axs[0, k].set_title(f"{SHORT[CLASSES[c]]}" + ("" if correct else "*") + f"\n({p[c]:.2f})",
                            fontsize=7, pad=2, linespacing=1.1)
        print(f"  col {k + 1}/{len(rows)} {SHORT[CLASSES[c]]:>4} conf {p[c]:.3f} [{time.time() - t0:.0f}s]",
              flush=True)
    save(fig, name)


def fig_errors(ex, ds, idx, y_true, probs_saved, name):
    if not idx:
        return print("  [skip] no misclassified test images")
    cols = ["Original", "Grad-CAM (predicted)", "Grad-CAM (true)"]
    cell = (COL_W - 0.45) / len(cols)
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(COL_W, cell * len(idx) + 0.2), squeeze=False,
                            gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for r, i in enumerate(idx):
        x = ds[i][0]
        rgb = to_rgb(x)
        p = probs_saved[i]  # reported (saved) prediction; the CAMs explain the live model on it
        t, pr = int(y_true[i]), int(p.argmax())
        imgs = [rgb, overlay(rgb, ex.cam("gradcam", x, pr)), overlay(rgb, ex.cam("gradcam", x, t))]
        for k, img in enumerate(imgs):
            ax = axs[r, k]
            style_cell(ax)
            ax.imshow(small(np.asarray(img)), interpolation="lanczos")
            if r == 0:
                ax.set_title(cols[k], fontsize=6.5, pad=2)
        axs[r, 0].set_ylabel(f"True: {SHORT[CLASSES[t]]}\nPred: {SHORT[CLASSES[pr]]}\n({p[pr]:.2f})",
                             fontsize=6.5, rotation=0, ha="right", va="center", labelpad=3)
        for k, cls in ((1, pr), (2, t)):
            axs[r, k].text(0.03, 0.03, f"{SHORT[CLASSES[cls]]}: " + (f"{p[cls]:.2f}" if p[cls] >= 0.01 else "<0.01"), transform=axs[r, k].transAxes,
                           fontsize=5.5, color="white", ha="left", va="bottom",
                           bbox=dict(boxstyle="round,pad=0.15", fc=OURS_COLOR if k == 1 else "0.25", ec="none",
                                     alpha=0.85))
    save(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aglretnet")
    ap.add_argument("--runs-dir", default=str(config.RUNS_DIR))
    ap.add_argument("--out-dir", default=None, help="write OUT/figures instead of results/figures")
    ap.add_argument("--suffix", default=None, help="figure-name suffix (default: '' for aglretnet, "
                                                   "'_<model>' otherwise)")
    ap.add_argument("--lime-samples", type=int, default=500)
    ap.add_argument("--lime-batch", type=int, default=25)
    ap.add_argument("--score-batch", type=int, default=16)
    ap.add_argument("--skip", nargs="*", default=[], choices=["gradcampp", "score_cam", "lime", "agz"])
    ap.add_argument("--no-errors", action="store_true")
    args = ap.parse_args()
    if args.out_dir:
        plot_style.FIG_DIR = Path(args.out_dir) / "figures"
    suffix = args.suffix if args.suffix is not None else ("" if args.model == "aglretnet" else f"_{args.model}")

    run = Path(args.runs_dir) / args.model
    if not (run / "best.pt").exists() or not (run / "test_preds.npz").exists():
        raise SystemExit(f"missing {run}/best.pt or test_preds.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)

    model = build_model(args.model)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval().to(device)
    for prm in model.parameters():   # CAM hooks only need activation gradients
        prm.requires_grad_(False)
    cfg = model.data_cfg
    print(f"{DISPLAY_NAMES.get(args.model, args.model)}: input {cfg['size']}px, vessel={cfg['vessel']}, "
          f"device={device}")

    z = np.load(run / "test_preds.npz", allow_pickle=True)
    probs, y, ids = z["probs"], z["y"], z["ids"].astype(str)
    te = load_split("test").set_index("id").loc[ids].reset_index()   # align rows to the npz order
    assert (te.y.values == y).all(), "test_preds.npz labels do not match data.load_split('test')"
    ds = FundusDataset(te, cfg["size"], train=False, vessel=cfg["vessel"])

    ex = Explainer(model, device, args.lime_samples, args.lime_batch, args.score_batch)
    picks = select_examples(probs, y)
    rows = [(c, i, ok) for c, (i, ok) in sorted(picks.items())]
    use_agz = "agz" not in args.skip and has_agz(model, ds[rows[0][1]][0][None].to(device))

    # sanity check: live predictions vs saved predictions
    live = np.concatenate([ex.probs(ds[i][0][None]) for _, i, _ in rows])
    agree = (live.argmax(1) == probs[[i for _, i, _ in rows]].argmax(1)).mean()
    if agree < 1:
        print(f"  WARNING: live model agrees with test_preds.npz on only {agree:.0%} of the selected images "
              "(checkpoint / predictions mismatch?)")

    print("fig16_xai ...")
    fig_xai(ex, ds, rows, use_agz, set(args.skip), model, f"fig16_xai{suffix}", probs)
    if not args.no_errors:
        print("fig17_errors ...")
        fig_errors(ex, ds, select_errors(probs, y), y, probs, f"fig17_errors{suffix}")
    print(f"Figures -> {plot_style.FIG_DIR}")


if __name__ == "__main__":
    main()
