"""AGL-RetNet: Anatomy-Guided Global-Local Attention Network for multi-disease fundus classification.

Architecture (full model, "aglretnet"):
  Input      RGB fundus image + Frangi vessel map as a 4th channel, 768x768. The pretrained
             ConvNeXt V2 stem is adapted to 4 channels by timm (in_chans=4).
  Global     The input is downsampled (antialiased) to 384x384 and encoded by a ConvNeXt V2-T
             backbone into Fg (B x 768 x 12 x 12). A light saliency head (1x1 conv - GELU -
             1x1 conv) turns Fg into a spatial attention map A (softmax over positions). The
             global descriptor g = W[GAP(Fg) ; sum(A * Fg)] (768-d); attention pooling gives A
             a gradient, so it learns where the discriminative anatomy is.
  AGZ        Anatomy-Guided Zoom: the top-K=2 peaks of A (non-maximum suppression around the
             first peak) define square boxes of side 0.35 of the image, clamped inside it. Each
             box is cropped from the full-resolution 768px input with RoIAlign to 224x224 (all
             channels, incl. vessels) and encoded by the *same* backbone (weight sharing) into
             local descriptors l1, l2. Peak selection is non-differentiable.
  GLAF       Global-Local Attention Fusion: tokens [g, l1, l2] + learned token-type embeddings;
             g queries all tokens through 8-head attention (dim 768), followed by a residual
             MLP, giving the fused vector f -> LayerNorm -> Dropout -> Linear(9).
  Loss       Class-balanced focal loss (effective number of samples, Cui et al. 2019,
             gamma=2). beta=0.99 keeps the re-weighting mild because the sampler already
             balances classes; it mainly compensates for the few unique minority images. Applied on the main head, plus deep supervision on auxiliary heads
             over g and mean(l1, l2): L = L_main + 0.3 * (L_aux_g + L_aux_l).

Ablation (three rows):
  agl_global  global branch only, RGB 384, GAP head, label-smoothed CE (= ConvNeXt V2-T baseline)
  agl_glaf    + vessel-map channel, saliency head, AGZ local branch (768px input) and GLAF fusion
  aglretnet   + class-balanced focal loss (full model)

XAI hooks: `global_feat` (Grad-CAM target layer, global path only), `attention_map(x)`,
`zoom_boxes(x)` (zoom variants only).
"""
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from config import CLASSES, META_DIR

BACKBONE = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
GLOBAL_SIZE = 384     # global-branch resolution
HIRES_SIZE = 768      # input resolution of the zoom variants
CROP_SIZE = 224       # RoIAlign output side for each zoom crop
BOX_FRAC = 0.35       # zoom box side as a fraction of the image side
NUM_ZOOM = 2          # K peaks
NMS_RADIUS = 2        # feature cells suppressed around a selected peak (5x5 window)
AUX_WEIGHT = 0.3

VARIANTS = {          # name: (vessel + zoom + GLAF, focal)
    "agl_global": (False, False),
    "agl_glaf": (True, False),
    "aglretnet": (True, True),
}


class GLAF(nn.Module):
    """Global-Local Attention Fusion: the global token attends over [g, l1, ..., lK]."""

    def __init__(self, dim=768, heads=8, n_tokens=1 + NUM_ZOOM, mlp_ratio=1.0, drop=0.1):
        super().__init__()
        self.type_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))  # token type / position
        nn.init.trunc_normal_(self.type_embed, std=0.02)
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(hidden, dim))

    def forward(self, g, locals_):                       # g: B x D, locals_: B x K x D
        tokens = torch.cat([g[:, None], locals_], 1) + self.type_embed
        q, kv = self.norm_q(tokens[:, :1]), self.norm_kv(tokens)
        f = tokens[:, 0] + self.attn(q, kv, kv, need_weights=False)[0][:, 0]
        return f + self.mlp(f)


class CBFocalLoss(nn.Module):
    """Class-balanced focal loss with effective-number weights w_c = (1-b) / (1-b^n_c),
    normalised so that sum(w) = number of classes."""

    def __init__(self, counts, beta=0.99, gamma=2.0):
        super().__init__()
        counts = np.asarray(counts, dtype=np.float64)
        w = (1.0 - beta) / (1.0 - np.power(beta, counts))
        w = w / w.sum() * len(counts)
        self.register_buffer("weight", torch.tensor(w, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)
        focal = (1.0 - logp.exp()).pow(self.gamma)
        return (-self.weight[y] * focal * logp).mean()


def train_class_counts():
    df = pd.read_csv(META_DIR / "splits.csv", dtype={"id": str})
    return np.bincount(df[df.split == "train"].y, minlength=len(CLASSES))


class AGLRetNet(nn.Module):
    def __init__(self, vessel=True, zoom=True, focal=True, pretrained=True):
        super().__init__()
        in_ch, dim, n_cls = 4 if vessel else 3, 768, len(CLASSES)
        self.zoom = zoom
        self.data_cfg = dict(size=HIRES_SIZE if zoom else GLOBAL_SIZE, vessel=vessel)
        # Shared backbone; num_classes=0 keeps the pretrained head LayerNorm used after pooling.
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0, in_chans=in_ch)
        self.global_feat = nn.Identity()  # Grad-CAM target layer (global path only)

        if zoom:
            self.saliency = nn.Sequential(nn.Conv2d(dim, dim // 4, 1), nn.GELU(), nn.Conv2d(dim // 4, 1, 1))
            self.g_proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
            self.fuse = GLAF(dim)
            self.aux_g = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_cls))
            self.aux_l = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_cls))
        self.norm = nn.LayerNorm(dim) if zoom else nn.Identity()  # GAP path is already normed
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(dim, n_cls)
        self.criterion = CBFocalLoss(train_class_counts()) if focal else None

    # ---- building blocks -------------------------------------------------------------
    def pooled(self, fmap):
        """GAP + pretrained head LayerNorm -> B x 768."""
        return self.backbone.forward_head(fmap, pre_logits=True)

    def global_branch(self, x):
        if x.shape[-1] != GLOBAL_SIZE:
            x = F.interpolate(x, size=(GLOBAL_SIZE, GLOBAL_SIZE), mode="bilinear",
                              align_corners=False, antialias=True)
        return self.global_feat(self.backbone.forward_features(x))

    def attention_logits(self, fg):
        return self.saliency(fg).flatten(1)               # B x (h*w)

    def peak_boxes(self, att_logits, h, w):
        """Top-K peaks with NMS -> B x K x 4 normalised boxes (x1, y1, x2, y2)."""
        a = att_logits.detach().float().view(-1, h, w).clone()
        B = a.shape[0]
        ys = torch.arange(h, device=a.device).view(1, h, 1)
        xs = torch.arange(w, device=a.device).view(1, 1, w)
        boxes = []
        for _ in range(NUM_ZOOM):
            idx = a.flatten(1).argmax(1)
            py, px = (idx // w).view(B, 1, 1), (idx % w).view(B, 1, 1)
            cx, cy = (px.view(B).float() + 0.5) / w, (py.view(B).float() + 0.5) / h
            half = BOX_FRAC / 2
            cx, cy = cx.clamp(half, 1 - half), cy.clamp(half, 1 - half)  # keep box inside image
            boxes.append(torch.stack([cx - half, cy - half, cx + half, cy + half], 1))
            suppress = ((ys - py).abs() <= NMS_RADIUS) & ((xs - px).abs() <= NMS_RADIUS)
            a = a.masked_fill(suppress, float("-inf"))
        return torch.stack(boxes, 1)

    def local_branch(self, x, boxes):
        """RoIAlign crops from the full-resolution input -> shared backbone -> B x K x 768."""
        B, K, S = x.shape[0], boxes.shape[1], x.shape[-1]
        rois = torch.cat([torch.arange(B, device=x.device, dtype=boxes.dtype).repeat_interleave(K)[:, None],
                          boxes.reshape(B * K, 4) * S], 1)
        crops = roi_align(x.float(), rois.float(), output_size=CROP_SIZE, spatial_scale=1.0,
                          sampling_ratio=2, aligned=True).to(x.dtype)
        return self.pooled(self.backbone.forward_features(crops)).view(B, K, -1)

    # ---- forward ---------------------------------------------------------------------
    def _forward(self, x):
        fg = self.global_branch(x)
        if not self.zoom:
            f = self.pooled(fg)
            return dict(logits=self.head(self.drop(f)), feat=f)
        B, _, h, w = fg.shape
        att_logits = self.attention_logits(fg)
        att = att_logits.float().softmax(1).to(fg.dtype)                 # B x (h*w), sums to 1
        attn_pool = torch.einsum("bn,bcn->bc", att, fg.flatten(2))
        g = self.g_proj(torch.cat([self.pooled(fg), attn_pool], 1))
        loc = self.local_branch(x, self.peak_boxes(att_logits, h, w))    # B x K x 768
        f = self.fuse(g, loc)
        f = self.norm(f)
        return dict(logits=self.head(self.drop(f)), feat=f,
                    aux_g=self.aux_g(g), aux_l=self.aux_l(loc.mean(1)))

    def forward(self, x):
        out = self._forward(x)
        if not self.training:
            return out["logits"]
        out.pop("feat")
        return out

    def extract(self, x):
        out = self._forward(x)
        return out["logits"], out["feat"]

    def compute_loss(self, out, y):
        crit = self.criterion or (lambda z, t: F.cross_entropy(z.float(), t, label_smoothing=0.1))
        loss = crit(out["logits"], y)
        if "aux_g" in out:
            loss = loss + AUX_WEIGHT * (crit(out["aux_g"], y) + crit(out["aux_l"], y))
        return loss

    # ---- XAI helpers -----------------------------------------------------------------
    @torch.no_grad()
    def attention_map(self, x):
        """Saliency map A at feature resolution (B x h x w), min-max scaled to [0, 1]."""
        self._need_zoom()
        fg = self.global_branch(x)
        B, _, h, w = fg.shape
        a = self.attention_logits(fg).float().softmax(1)
        a = a - a.min(1, keepdim=True)[0]
        a = a / a.max(1, keepdim=True)[0].clamp_min(1e-12)
        return a.view(B, h, w)

    @torch.no_grad()
    def zoom_boxes(self, x):
        """AGZ boxes, B x K x 4, normalised (x1, y1, x2, y2) relative to the input image."""
        self._need_zoom()
        fg = self.global_branch(x)
        return self.peak_boxes(self.attention_logits(fg), *fg.shape[-2:])

    def _need_zoom(self):
        if not self.zoom:
            raise RuntimeError("attention_map / zoom_boxes require a zoom variant")


def build_aglretnet(name, pretrained=True):
    if name not in VARIANTS:
        raise ValueError(f"unknown AGL-RetNet variant {name!r}; choose from {list(VARIANTS)}")
    full, focal = VARIANTS[name]
    return AGLRetNet(vessel=full, zoom=full, focal=focal, pretrained=pretrained)
