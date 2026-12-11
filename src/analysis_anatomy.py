"""Anatomical analysis of AGL-RetNet's attention and Anatomy-Guided Zoom (GPU).

fig_anatomy       class-mean attention maps overlaid on the class-mean fundus image
table_anatomy.csv per class: % of test images in which an AGZ box (any / the first, strongest)
                  contains the automatically localised optic-disc (OD) centre, and the same for
                  the approximate fovea (macula centre).
table_anatomy_per_image.csv  per-image OD / fovea estimates and box coordinates (for auditing).

Landmark heuristics (on the cached CLAHE image, 256 px working resolution):
  OD     z(DoG of the LAB lightness, sigma W/60 - W/10) + 0.5 z(vessel density, sigma W/30),
         computed with normalised convolution inside the field-of-view mask so that discs at
         the FOV border are not suppressed; argmax.  ~85-90% correct on a visual check of 72 test images
         (failures: montage / wide-field images, dense exudates, discs cut by the FOV border).
  Fovea  darkest blob (Gaussian sigma W/40) in a window 0.15-0.35 W temporal to the OD and
         within +/-0.10 W vertically (fovea lies ~2.5 disc diameters temporal to the disc);
         both sides are searched when the disc is near the image centre.

Usage (from src/):
    python analysis_anatomy.py                          # aglretnet, runs/ -> results/
    python analysis_anatomy.py --out-dir X              # writes X/figures and X/tables
Testing: --untrained (no checkpoint: pretrained backbone, random heads), --per-class N.
"""
import argparse
import time
from pathlib import Path

import plot_style  # noqa: F401  (must be imported before pyplot)
from plot_style import PAGE_W, save

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config
from config import CACHE_DIR, CLASSES, DISPLAY_NAMES, SEED, SHORT
from data import FundusDataset, load_split, worker_init
from models import build_model
from preprocess import fov_mask

W = 256          # working / display resolution of the landmark heuristics and mean images


# ---------------------------------------------------------------- landmarks
def _load_small(rid):
    bgr = cv2.imread(str(CACHE_DIR / "rgb" / f"{rid}.jpg"))
    return cv2.resize(bgr, (W, W), interpolation=cv2.INTER_AREA)


def landmarks(rid):
    """Return (od_x, od_y, fov_x, fov_y) normalised to [0, 1] for one cached image."""
    bgr = _load_small(rid)
    m = cv2.erode(fov_mask(bgr), np.ones((5, 5), np.uint8)).astype(np.float32)
    mb = m > 0
    if mb.sum() < 100:
        return np.nan, np.nan, np.nan, np.nan

    def nblur(a, s):  # normalised convolution inside the FOV
        return cv2.GaussianBlur(a * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-3)

    def z(a):
        return (a - a[mb].mean()) / (a[mb].std() + 1e-6)

    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    ves = cv2.imread(str(CACHE_DIR / "vessel" / f"{rid}.png"), cv2.IMREAD_GRAYSCALE)
    ves = cv2.resize(ves, (W, W), interpolation=cv2.INTER_AREA).astype(np.float32)
    score = z(nblur(L, W / 60) - nblur(L, W / 10)) + 0.5 * z(nblur(ves, W / 30))
    score[~mb] = -np.inf
    oy, ox = np.unravel_index(np.argmax(score), score.shape)

    # fovea: darkest blob temporal to the disc (towards the image centre horizontally)
    dark = -nblur(L, W / 40)
    yy, xx = np.mgrid[:W, :W]
    if abs(ox - W / 2) < 0.12 * W:   # disc near the centre: the temporal side is ambiguous, search both
        dx = np.abs(xx - ox)
    else:
        dx = (xx - ox) * (1.0 if ox < W / 2 else -1.0)
    win = mb & (dx >= 0.15 * W) & (dx <= 0.35 * W) & (np.abs(yy - oy) <= 0.10 * W)
    if win.sum() < 20:  # disc near the centre / window outside the FOV: central region instead
        win = mb & (np.hypot(xx - W / 2, yy - W / 2) <= 0.2 * W)
    dark[~win] = -np.inf
    fy, fx = np.unravel_index(np.argmax(dark), dark.shape)
    return (ox + 0.5) / W, (oy + 0.5) / W, (fx + 0.5) / W, (fy + 0.5) / W


def inside(boxes, px, py):
    """boxes: N x K x 4 normalised; px, py: N -> N x K bool."""
    return ((boxes[..., 0] <= px[:, None]) & (px[:, None] <= boxes[..., 2]) &
            (boxes[..., 1] <= py[:, None]) & (py[:, None] <= boxes[..., 3]))


# ---------------------------------------------------------------- model pass
@torch.no_grad()
def run_model(model, te, cfg, device, batch, workers):
    ds = FundusDataset(te, cfg["size"], train=False, vessel=cfg["vessel"])
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                    worker_init_fn=worker_init, multiprocessing_context="spawn" if workers else None)
    atts, boxes = [], []
    for x, _, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            a = model.attention_map(x).float()
            b = model.zoom_boxes(x).float()
        atts.append(F.interpolate(a[:, None], size=(W, W), mode="bilinear", align_corners=False)[:, 0].cpu())
        boxes.append(b.cpu())
    return torch.cat(atts).numpy(), torch.cat(boxes).numpy()


# ---------------------------------------------------------------- figure
def style_img(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def mean_fundus(ids):
    acc = np.zeros((W, W, 3), np.float64)
    for rid in ids:
        acc += _load_small(rid)[..., ::-1]
    return (acc / max(len(ids), 1) / 255.0).astype(np.float32)


def overlay(rgb, heat, alpha=0.5):
    heat = (heat - heat.min()) / max(heat.max() - heat.min(), 1e-8)
    cmap = plt.get_cmap("jet")(heat)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * cmap, 0, 1)


def make_figure(te, att, name):
    """Class-mean attention maps: one row of 9 classes + all test images, full page width."""
    y = te.y.values
    panels = [(SHORT[c], np.nonzero(y == k)[0]) for k, c in enumerate(CLASSES)] + [("All", np.arange(len(y)))]
    fig, axes = plt.subplots(1, len(panels), figsize=(PAGE_W, 0.95))
    for ax, (title, idx) in zip(axes, panels):
        style_img(ax)
        if len(idx):
            ax.imshow(overlay(mean_fundus(te.id.values[idx]), att[idx].mean(0)), interpolation="bilinear")
        ax.set_title(f"{title} (n={len(idx)})", fontsize=6.5, pad=1.5)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.86, wspace=0.04)
    save(fig, name)


# ---------------------------------------------------------------- table
def anatomy_table(te, boxes, lm):
    odx, ody, fvx, fvy = (lm[:, i] for i in range(4))
    od_in, fv_in = inside(boxes, odx, ody), inside(boxes, fvx, fvy)
    rows = []
    for c in CLASSES + ["All"]:
        sel = np.ones(len(te), bool) if c == "All" else (te.label.values == c)
        sel &= ~np.isnan(odx)
        n = int(sel.sum())
        pct = (lambda v: 100.0 * v[sel].mean() if n else np.nan)
        rows.append(dict(
            cls=c, abbr=SHORT.get(c, "All"), n=n,
            od_any_box=pct(od_in.any(1)), od_box1=pct(od_in[:, 0]),
            macula_any_box=pct(fv_in.any(1)), macula_box1=pct(fv_in[:, 0]),
            od_or_macula_any_box=pct(od_in.any(1) | fv_in.any(1)),
            median_box1_od_dist=float(np.median(np.hypot(
                (boxes[sel, 0, 0] + boxes[sel, 0, 2]) / 2 - odx[sel],
                (boxes[sel, 0, 1] + boxes[sel, 0, 3]) / 2 - ody[sel]))) if n else np.nan,
        ))
    return pd.DataFrame(rows)


def write_tex(df, path, model):
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Anatomical localisation of the Anatomy-Guided Zoom (AGZ) boxes of "
             + DISPLAY_NAMES.get(model, model) + r" on the test set: percentage of images in which a zoom "
             r"box contains the automatically localised optic-disc centre or fovea.}",
             r"\label{tab:anatomy}", r"\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Optic disc (\%)} & \multicolumn{2}{c}{Macula (\%)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Class & $n$ & Any box & Box 1 & Any box & Box 1 \\", r"\midrule"]
    for _, r in df.iterrows():
        if r.cls == "All":
            lines.append(r"\midrule")
        lines.append(f"{r.cls} & {r.n} & {r.od_any_box:.1f} & {r.od_box1:.1f} & "
                     f"{r.macula_any_box:.1f} & {r.macula_box1:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aglretnet")
    ap.add_argument("--runs-dir", default=str(config.RUNS_DIR))
    ap.add_argument("--out-dir", default=None, help="write OUT/figures and OUT/tables instead of results/")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--untrained", action="store_true", help="testing: run without a checkpoint")
    ap.add_argument("--per-class", type=int, default=0, help="testing: first N test images per class")
    args = ap.parse_args()
    table_dir = config.TABLE_DIR
    if args.out_dir:
        plot_style.FIG_DIR = Path(args.out_dir) / "figures"
        table_dir = Path(args.out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    ckpt = Path(args.runs_dir) / args.model / "best.pt"
    if not ckpt.exists() and not args.untrained:
        print(f"[skip] {ckpt} not found (train {args.model} first, or pass --untrained for a dry run)")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model)
    if not (hasattr(model, "attention_map") and hasattr(model, "zoom_boxes")):
        raise SystemExit(f"{args.model} has no attention_map / zoom_boxes (needs an AGZ variant)")
    if ckpt.exists() and not args.untrained:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        print("  WARNING: untrained model (random saliency head) - for testing only")
    model.eval().to(device)
    cfg = model.data_cfg

    te = load_split("test")
    if args.per_class:
        te = te.groupby("y", group_keys=False).head(args.per_class).reset_index(drop=True)
    print(f"{DISPLAY_NAMES.get(args.model, args.model)}: {len(te)} test images, input {cfg['size']}px, "
          f"vessel={cfg['vessel']}, device={device}")

    t0 = time.time()
    att, boxes = run_model(model, te, cfg, device, args.batch, args.workers)
    print(f"  attention + boxes: {time.time() - t0:.0f}s")
    t0 = time.time()
    lm = np.array([landmarks(r) for r in te.id.values], dtype=np.float64)
    print(f"  landmarks: {time.time() - t0:.0f}s")

    make_figure(te, att, "fig_anatomy")
    df = anatomy_table(te, boxes, lm)
    df.round(2).to_csv(table_dir / "table_anatomy.csv", index=False)
    write_tex(df, table_dir / "table_anatomy.tex", args.model)
    per = pd.DataFrame(dict(id=te.id.values, label=te.label.values, od_x=lm[:, 0], od_y=lm[:, 1],
                            fovea_x=lm[:, 2], fovea_y=lm[:, 3]))
    for k in range(boxes.shape[1]):
        for j, n in enumerate(["x1", "y1", "x2", "y2"]):
            per[f"box{k + 1}_{n}"] = boxes[:, k, j]
    per.round(4).to_csv(table_dir / "table_anatomy_per_image.csv", index=False)

    print("\n" + df[["abbr", "n", "od_any_box", "od_box1", "macula_any_box", "macula_box1"]]
          .to_string(index=False, float_format=lambda v: f"{v:5.1f}"))
    print(f"\nFigure -> {plot_style.FIG_DIR}/fig_anatomy.(png|pdf); tables -> {table_dir}")


if __name__ == "__main__":
    main()
