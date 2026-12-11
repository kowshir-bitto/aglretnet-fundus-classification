"""Fig. 8 - AGL-RetNet architecture diagram (vector, matplotlib only).

Writes results/figures/fig8_architecture.{png,pdf} (full page width) and
results/figures/fig8_architecture_col.{png,pdf} (single-column variant).

Colour coding: global path = blue, local / zoom path = orange,
fusion = green, loss = grey. The attention map, zoom boxes, crops and class
scores are the trained model's real outputs for one test image (meta/arch_example.npz,
written by export_example()).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CACHE_DIR, META_DIR  # noqa: E402
from plot_style import PAGE_W, COL_W, PALETTE, plt, save  # noqa: E402
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Polygon,  # noqa: E402
                                Rectangle)

plt.rcParams.update({
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
})

IMG_ID = "01676"            # Glaucoma test image; AGZ boxes land on the optic disc and macula
EXAMPLE = META_DIR / "arch_example.npz"

BLUE, ORANGE, GREEN, GREY = PALETTE[0], PALETTE[1], PALETTE[2], "#7F7F7F"
INK = "#1A1A1A"


def tint(hex_c, a):
    """Blend a hex colour with white (a = 0 white, 1 full colour)."""
    c = np.array([int(hex_c[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - a * (1 - c))


# ------------------------------------------------------------------ data
def export_example():
    """Run the trained AGL-RetNet on IMG_ID and cache its attention map, boxes and scores."""
    import torch
    from data import FundusDataset, load_split
    from models import build_model
    from config import RUNS_DIR
    model = build_model("aglretnet").eval()
    model.load_state_dict(torch.load(RUNS_DIR / "aglretnet" / "best.pt", map_location="cpu"))
    df = load_split("test")
    x = FundusDataset(df[df.id == IMG_ID], model.data_cfg["size"], vessel=True)[0][0][None]
    with torch.no_grad():
        probs = model(x).softmax(1)[0].numpy()
        att, boxes = model.attention_map(x)[0].numpy(), model.zoom_boxes(x)[0].numpy()
    np.savez(EXAMPLE, id=IMG_ID, probs=probs, attention=att, boxes=boxes)


def load_images():
    if not EXAMPLE.exists() or str(np.load(EXAMPLE)["id"]) != IMG_ID:
        export_example()
    ex = np.load(EXAMPLE)
    rgb = np.asarray(Image.open(CACHE_DIR / "rgb" / f"{IMG_ID}.jpg").convert("RGB"))
    ves = np.asarray(Image.open(CACHE_DIR / "vessel" / f"{IMG_ID}.png").convert("L"))
    S = rgb.shape[0]
    crops = [rgb[int(y1 * S):int(y2 * S), int(x1 * S):int(x2 * S)] for x1, y1, x2, y2 in ex["boxes"]]
    return rgb, ves, crops, ex["attention"], ex["boxes"], ex["probs"]


# --------------------------------------------------------------- drawing
class Canvas:
    def __init__(self, ax, fs=7.0):
        self.ax = ax
        self.fs = fs

    def box(self, x, y, w, h, color, title=None, sub=None, fill=0.14,
            lw=0.8, ls="-", r=0.04, fs=None, title_dy=0.0, z=2):
        fs = fs or self.fs
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=tint(color, fill) if fill else "white", ec=color,
                           lw=lw, ls=ls, zorder=z)
        self.ax.add_patch(p)
        cx = x + w / 2
        if title and sub:
            self.text(cx, y + h * 0.62 + title_dy, title, fs=fs, bold=True)
            self.text(cx, y + h * 0.27 + title_dy, sub, fs=fs - 1, italic=True)
        elif title:
            self.text(cx, y + h / 2 + title_dy, title, fs=fs, bold=True)
        return p

    def text(self, x, y, s, fs=None, bold=False, italic=False, color=INK,
             ha="center", va="center", z=6, **kw):
        return self.ax.text(x, y, s, fontsize=fs or self.fs,
                            fontweight="bold" if bold else "normal",
                            fontstyle="italic" if italic else "normal",
                            color=color, ha=ha, va=va, zorder=z, **kw)

    def arrow(self, pts, color=INK, lw=0.8, ls="-", head=True, z=3, ms=6):
        """Poly-line arrow through pts (list of (x, y)); head at the end."""
        for i in range(len(pts) - 1):
            last = i == len(pts) - 2
            style = "-|>" if (last and head) else "-"
            a = FancyArrowPatch(pts[i], pts[i + 1], arrowstyle=style,
                                mutation_scale=ms, color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, zorder=z,
                                capstyle="butt", joinstyle="miter")
            self.ax.add_patch(a)

    def image(self, arr, x, y, w, h, cmap=None, border=None, lw=0.6, z=4,
              interp="antialiased", alpha=None):
        self.ax.imshow(arr, extent=(x, x + w, y, y + h), cmap=cmap, zorder=z,
                       interpolation=interp, aspect="auto", alpha=alpha)
        if border:
            self.ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=border,
                                        lw=lw, zorder=z + 0.1))

    def backbone(self, x, y, w, h, color, label, sub):
        """Trapezoid encoder with four stage stripes."""
        sh = 0.22 * h
        poly = Polygon([(x, y), (x + w, y + sh), (x + w, y + h - sh), (x, y + h)],
                       closed=True, fc=tint(color, 0.14), ec=color, lw=0.8, zorder=2)
        self.ax.add_patch(poly)
        for k in range(1, 4):
            xs = x + w * k / 4
            d = sh * k / 4
            self.ax.plot([xs, xs], [y + d, y + h - d], color=tint(color, 0.45),
                         lw=0.5, zorder=2.5)
        self.text(x + w / 2, y + h * 0.58, label, bold=True)
        self.text(x + w / 2, y + h * 0.36, sub, fs=self.fs - 1, italic=True)

    def cuboid(self, x, y, w, h, d, color, n=4):
        """Feature-map cuboid; (x, y) is the front face's lower-left corner."""
        fc = tint(color, 0.30)
        ax = self.ax
        ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d),
                              (x + w, y + h)], fc=tint(color, 0.55), ec=color,
                             lw=0.6, zorder=3))
        ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d),
                              (x + w, y + h)], fc=tint(color, 0.75), ec=color,
                             lw=0.6, zorder=3))
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=color, lw=0.6, zorder=3))
        for k in range(1, n):
            ax.plot([x + w * k / n] * 2, [y, y + h], color=tint(color, 0.6), lw=0.35,
                    zorder=3.1)
            ax.plot([x, x + w], [y + h * k / n] * 2, color=tint(color, 0.6), lw=0.35,
                    zorder=3.1)

    def token(self, x, y, s, color, w=0.2, h=0.17, fs=None):
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                         boxstyle="round,pad=0,rounding_size=0.025",
                                         fc=tint(color, 0.35), ec=color, lw=0.7,
                                         zorder=5))
        self.text(x, y, s, fs=fs or self.fs)

    def vector(self, x, y, color, label, n=5, cw=0.055, ch=0.05, side="right",
               fs=None):
        """Vertical stack of cells representing a feature vector."""
        h = n * ch
        for k in range(n):
            self.ax.add_patch(Rectangle((x - cw / 2, y - h / 2 + k * ch), cw, ch,
                                        fc=tint(color, 0.25 + 0.5 * ((k * 7) % 5) / 4),
                                        ec=color, lw=0.45, zorder=5))
        if label:
            dx = cw / 2 + 0.04
            if side == "right":
                self.text(x + dx, y, label, fs=fs, ha="left")
            elif side == "top":
                self.text(x, y + h / 2 + 0.07, label, fs=fs)
            else:
                self.text(x, y - h / 2 - 0.07, label, fs=fs)
        return h


def draw_boxes_on(c, x, y, s, boxes, lw=0.9):
    """Draw the AGZ crop boxes (normalised x1, y1, x2, y2) on an image placed at (x, y, s, s)."""
    for x1, y1, x2, y2 in boxes:
        c.ax.add_patch(Rectangle((x + x1 * s, y + s - y2 * s), (x2 - x1) * s, (y2 - y1) * s,
                                 fill=False, ec=ORANGE, lw=lw, zorder=5))


# ---------------------------------------------------------- full width
def full_figure():
    rgb, ves, crops, A, boxes, probs = load_images()
    W, H = PAGE_W, 3.1
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()
    c = Canvas(ax, fs=7.0)

    YT = 2.42   # global row centre
    YB = 0.98   # local row centre

    # ---- 1. input (vessel map behind, RGB in front)
    s = 0.72
    ix, iy = 0.04, YT - s / 2 - 0.05
    c.image(np.dstack([ves] * 3), ix + 0.10, iy + 0.10, s, s, border="#555555", z=3)
    c.image(rgb, ix, iy, s, s, border="#555555", z=4)
    icx = ix + s / 2 + 0.05
    c.text(icx, iy + s + 0.22, "Input", bold=True)
    c.text(icx, iy - 0.10, "RGB + vessel map", fs=6.3)
    c.text(icx, iy - 0.23, r"$768\times768\times4$", fs=6.3)
    in_r = ix + s + 0.10

    # ---- 2. global branch
    dx0, dw, bh = 0.98, 0.46, 0.60
    c.arrow([(in_r + 0.02, YT), (dx0, YT)], color=BLUE)
    c.box(dx0, YT - bh / 2, dw, bh, BLUE, "Down-\nsample", None, title_dy=0.07,
          fs=6.8)
    c.text(dx0 + dw / 2, YT - 0.19, r"$384\times384$", fs=6.0)

    bx0, bw = 1.56, 0.80
    c.arrow([(dx0 + dw, YT), (bx0, YT)], color=BLUE)
    c.backbone(bx0, YT - 0.42, bw, 0.84, BLUE, "ConvNeXt V2-T", "(shared)")

    fx0 = 2.48
    c.arrow([(bx0 + bw, YT), (fx0, YT)], color=BLUE)
    c.cuboid(fx0, YT - 0.19, 0.28, 0.32, 0.08, BLUE)
    c.text(fx0 - 0.02, YT + 0.30, r"$\mathbf{F}_g$", fs=7.5, ha="right")
    c.text(fx0 + 0.18, YT - 0.30, r"$12\times12\times768$", fs=6.0)
    f_r = fx0 + 0.36

    hx0, hw = 2.98, 0.52
    c.arrow([(f_r, YT), (hx0, YT)], color=BLUE)
    c.box(hx0, YT - 0.3, hw, 0.6, BLUE, "Attention\nhead", None, title_dy=0.08,
          fs=6.8)
    c.text(hx0 + hw / 2, YT - 0.18, "conv, softmax", fs=6.0, italic=True)

    ax0, asz = 3.64, 0.46
    acx = ax0 + asz / 2
    c.arrow([(hx0 + hw, YT), (ax0, YT)], color=BLUE)
    # softmax attention is peaky: show A^0.5 over a dimmed thumbnail so the peaks are readable
    c.image(rgb[::8, ::8] // 2, ax0, YT - asz / 2, asz, asz, z=4)
    c.image(np.clip(A, 0, 1) ** 0.5, ax0, YT - asz / 2, asz, asz, cmap="inferno", border=BLUE,
            lw=0.7, interp="bicubic", alpha=0.75, z=4.05)
    c.text(acx, YT + asz / 2 + 0.11, r"Attention map $\mathbf{A}$", fs=6.3)

    px0, pw = 4.24, 0.52
    c.arrow([(ax0 + asz, YT), (px0, YT)], color=BLUE)
    c.box(px0, YT - 0.3, pw, 0.6, BLUE, "Global\npooling", None, title_dy=0.08,
          fs=6.8)
    c.text(px0 + pw / 2, YT - 0.17, r"GAP $\|$ $\mathbf{A}\odot\mathbf{F}_g$", fs=5.6)
    # F_g skip connection into pooling (routed above the row)
    ytop = YT + 0.55
    c.arrow([(fx0 + 0.20, YT + 0.21), (fx0 + 0.20, ytop),
             (px0 + pw / 2, ytop), (px0 + pw / 2, YT + 0.30)], color=BLUE, lw=0.6)

    gx = 4.92
    c.arrow([(px0 + pw, YT), (gx - 0.05, YT)], color=BLUE)
    c.vector(gx, YT, BLUE, None)
    c.text(gx, YT + 0.22, r"$\mathbf{g}$", fs=7.5)

    # ---- 3. Anatomy-Guided Zoom (local row)
    zs = 0.84
    zx0, zx1 = 1.08, 2.86                      # AGZ panel extent
    zx, zy = zx1 - zs - 0.08, YB - zs / 2      # thumbnail
    c.box(zx0, zy - 0.16, zx1 - zx0, zs + 0.40, ORANGE, None, fill=0.08, z=1)
    c.image(rgb, zx, zy, zs, zs, border="#555555", z=4)
    draw_boxes_on(c, zx, zy, zs, boxes)
    tx = (zx0 + zx) / 2
    c.text(tx, zy + zs - 0.02, "AGZ", bold=True, fs=7.5)
    c.text(tx, zy + zs * 0.42, "Anatomy-\nGuided Zoom\n\ntop-$K$ = 2\npeaks + NMS",
           fs=6.0, linespacing=1.15)
    # full-resolution input -> AGZ
    c.arrow([(ix + s / 2, iy - 0.31), (ix + s / 2, YB), (zx0, YB)], color=ORANGE)
    c.text(ix + s / 2 - 0.07, (iy - 0.31 + YB) / 2 - 0.05, "full resolution",
           fs=6.0, italic=True, rotation=90)
    # A -> AGZ (elbow through the middle band)
    yel = 1.68
    c.arrow([(acx, YT - asz / 2), (acx, yel), (zx + zs / 2, yel),
             (zx + zs / 2, zy + zs + 0.24)], color=ORANGE)
    c.text((acx + zx + zs / 2) / 2 + 0.25, yel - 0.08, "peak locations", fs=6.0,
           italic=True)

    # RoIAlign -> two crops
    cs = 0.38
    cx0 = 3.18
    c.arrow([(zx1, YB), (cx0 - 0.03, YB)], color=ORANGE)
    c.text((zx1 + cx0) / 2 - 0.0, YB + 0.47, "RoI-\nAlign", fs=6.0, bold=True,
           linespacing=1.0)
    for k, cr in enumerate(crops):
        cy = YB + 0.03 if k == 0 else YB - cs - 0.03
        c.image(cr, cx0, cy, cs, cs, border=ORANGE, lw=0.8, z=4)
    c.text(cx0 + cs / 2, YB - cs - 0.13, r"$224\times224$", fs=6.0)

    # local backbone (shared) + GAP
    lb0, lbw = 3.72, 0.80
    c.arrow([(cx0 + cs, YB), (lb0, YB)], color=ORANGE)
    c.backbone(lb0, YB - 0.42, lbw, 0.84, ORANGE, "ConvNeXt V2-T", "(shared) + GAP")
    lx = 4.70
    c.arrow([(lb0 + lbw, YB), (lx - 0.05, YB)], color=ORANGE)
    c.vector(lx, YB + 0.18, ORANGE, None)
    c.vector(lx, YB - 0.18, ORANGE, None)
    lmid = (lx + 5.24) / 2
    c.text(lmid, YB + 0.29, r"$\mathbf{l}_1$", fs=7.5)
    c.text(lmid, YB - 0.07, r"$\mathbf{l}_2$", fs=7.5)

    # shared-weights link (dashed), with a gap where it meets the A->AGZ arrow
    ysh = 1.82
    c.arrow([(bx0 + bw / 2, YT - 0.42 + 0.02), (bx0 + bw / 2, ysh),
             (acx - 0.05, ysh)], color=GREY, lw=0.7, ls=(0, (3, 2)), head=False)
    c.arrow([(acx + 0.05, ysh), (lb0 + lbw / 2, ysh),
             (lb0 + lbw / 2, YB + 0.42)], color=GREY, lw=0.7, ls=(0, (3, 2)),
            head=False)
    c.text((bx0 + bw / 2 + acx) / 2 - 0.25, ysh + 0.08, "shared weights", fs=6.0,
           italic=True, color=GREY)

    # ---- 4. GLAF
    gl0, gl1 = 5.18, 6.34
    gy0, gy1 = 0.40, 2.95
    c.box(gl0, gy0, gl1 - gl0, gy1 - gy0, GREEN, None, fill=0.07, lw=0.9, z=1)
    c.text((gl0 + gl1) / 2 + 0.08, gy1 - 0.13, "GLAF", bold=True, fs=7.5)
    c.text((gl0 + gl1) / 2 + 0.08, gy1 - 0.27, "global–local fusion",
           fs=6.0, italic=True)
    tkx = 5.34
    c.token(tkx, YT, r"$\mathbf{g}$", BLUE)
    c.token(tkx, YB + 0.18, r"$\mathbf{l}_1$", ORANGE)
    c.token(tkx, YB - 0.18, r"$\mathbf{l}_2$", ORANGE)
    c.text(tkx + 0.02, YB - 0.42, "tokens +\ntype emb.", fs=6.0, italic=True,
           linespacing=1.0)
    c.arrow([(gx + 0.05, YT), (tkx - 0.10, YT)], color=BLUE)
    c.arrow([(lx + 0.05, YB + 0.18), (tkx - 0.10, YB + 0.18)], color=ORANGE)
    c.arrow([(lx + 0.05, YB - 0.18), (tkx - 0.10, YB - 0.18)], color=ORANGE)
    # MHA box
    m0, m1 = 5.62, 6.24
    my0, my1 = 1.96, 2.62
    mq, mkv = YT, 2.08
    busx = 5.50
    c.box(m0, my0, m1 - m0, my1 - my0, GREEN, "Multi-\nhead\nattention", None,
          fill=0.22, fs=6.4, title_dy=0.0)
    c.arrow([(tkx + 0.10, mq), (m0, mq)], color=BLUE)          # query
    for yy in (YB + 0.18, YB - 0.18):                          # bus for K, V
        c.arrow([(tkx + 0.10, yy), (busx, yy)], color=GREEN, head=False)
    c.arrow([(tkx + 0.10, mq), (busx, mq)], color=GREEN, head=False)
    c.arrow([(busx, YB - 0.18), (busx, mq)], color=GREEN, head=False)
    c.arrow([(busx, mkv), (m0, mkv)], color=GREEN)
    ax.plot([busx], [mq], "o", ms=1.8, color=GREEN, zorder=6)
    c.text(m0 - 0.06, mq + 0.08, r"$Q$", fs=6.0)
    c.text(busx - 0.03, mkv, r"$K,V$", fs=6.0, ha="right")
    # attention -> residual MLP -> fused feature f -> LN -> FC
    mcx = (m0 + m1) / 2
    mly = 1.70
    c.arrow([(mcx, my0), (mcx, mly + 0.11)], color=GREEN)
    c.box(m0, mly - 0.11, m1 - m0, 0.22, GREEN, "Res. MLP", None, fill=0.22, fs=6.4)
    fy = 1.36
    c.arrow([(mcx, mly - 0.11), (mcx, fy + 0.11)], color=GREEN)
    c.vector(mcx, fy, GREEN, None, n=4)
    c.text(mcx + 0.08, fy, r"$\mathbf{f}$", fs=7.5, ha="left")
    lny = 0.98
    c.arrow([(mcx, fy - 0.11), (mcx, lny + 0.15)], color=GREEN)
    c.box(m0, lny - 0.15, m1 - m0, 0.30, GREEN, "LN", None, fill=0.22, fs=6.4)
    fcy = 0.60
    c.arrow([(mcx, lny - 0.15), (mcx, fcy + 0.12)], color=GREEN)
    c.box(m0, fcy - 0.12, m1 - m0, 0.24, GREEN, "FC", None, fill=0.22, fs=6.4)

    # ---- 5. output classes (the model's softmax for this GL image)
    classes = ["CSCR", "DR", "DE", "GL", "HE", "MS", "MY", "RD", "RP"]
    ox0, rh = 6.50, 0.19
    oy_top = 2.38
    c.text(ox0 + 0.30, oy_top + 0.20, "Output", bold=True, fs=7.0)
    c.text(ox0 + 0.30, oy_top + 0.07, r"9 classes, $\hat{y}$", fs=6.0, italic=True)
    bar0, barw = ox0 + 0.30, 0.33
    for k, (cl, p) in enumerate(zip(classes, probs)):
        yk = oy_top - 0.10 - k * rh
        c.text(ox0 + 0.25, yk, cl, fs=6.0, ha="right")
        ax.add_patch(Rectangle((bar0, yk - 0.055), barw, 0.11, fc="#EFEFEF",
                               ec="none", zorder=4))
        ax.add_patch(Rectangle((bar0, yk - 0.055), barw * p, 0.11,
                               fc=GREEN if cl == "GL" else tint(GREEN, 0.5),
                               ec="none", zorder=5))
    ylast = oy_top - 0.10 - 8 * rh
    brx = ox0 - 0.06                    # bracket grouping the class scores
    ax.plot([brx + 0.04, brx, brx, brx + 0.04],
            [oy_top - 0.02, oy_top - 0.02, ylast - 0.08, ylast - 0.08],
            color=GREEN, lw=0.7, zorder=4)
    ymid = (oy_top - 0.02 + ylast - 0.08) / 2
    c.arrow([(m1, fcy), (6.38, fcy), (6.38, ymid), (brx - 0.01, ymid)],
            color=GREEN)

    # ---- 6. loss (deep supervision)
    L0, L1, Ly0, Ly1 = 1.08, 5.06, 0.04, 0.30
    c.box(L0, Ly0, L1 - L0, Ly1 - Ly0, GREY, None, fill=0.12, z=1)
    c.text(L0 + 0.07, (Ly0 + Ly1) / 2, "Loss", bold=True, fs=6.8, ha="left")
    c.text(L0 + 0.42, (Ly0 + Ly1) / 2,
           r"$\mathcal{L}=\mathcal{L}_{\mathrm{CB}}(\hat{y})+\lambda\,"
           r"[\,\mathcal{L}_{\mathrm{CB}}(\hat{y}_g)+\mathcal{L}_{\mathrm{CB}}"
           r"(\hat{y}_{l})\,]$,   $\lambda = 0.3$", fs=6.4, ha="left")
    c.text(L1 - 0.06, (Ly0 + Ly1) / 2, "class-balanced focal", fs=6.0,
           italic=True, ha="right", color="#555555")
    dash = (0, (2, 1.5))
    # main output -> loss
    c.arrow([(ox0 + 0.30, ylast - 0.12), (ox0 + 0.30, (Ly0 + Ly1) / 2),
             (L1, (Ly0 + Ly1) / 2)], color=GREY, lw=0.7, ls=dash)
    # auxiliary head on local vectors -> loss
    c.arrow([(lx, YB - 0.18 - 0.13), (lx, Ly1)], color=GREY, lw=0.7, ls=dash)
    c.text(lx + 0.05, (YB - 0.31 + Ly1) / 2, r"aux $\hat{y}_l$", fs=6.0,
           ha="left", color="#555555")
    # auxiliary head on g (stub)
    c.arrow([(gx, YT + 0.30), (gx, YT + 0.48)], color=GREY, lw=0.7, ls=dash)
    c.text(gx, YT + 0.56, r"aux $\hat{y}_g$", fs=6.0, color="#555555")
    return fig


if __name__ == "__main__":
    save(full_figure(), "fig8_architecture")
