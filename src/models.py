"""Model registry. Every model exposes:
  forward(x)  -> logits (or a dict with 'logits' in training, see compute_loss)
  extract(x)  -> (logits, penultimate feature vector)
  data_cfg    -> dict(size=int, vessel=bool) used by the data loader
  compute_loss(out, y) (optional; default is label-smoothed cross-entropy)
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BASELINES, CLASSES


class TimmClassifier(nn.Module):
    def __init__(self, timm_name, size):
        super().__init__()
        kw = {"img_size": size} if "dinov2" in timm_name else {}
        if timm_name.startswith("hiera") and size != 224:
            self.net = _hiera_at_size(timm_name, size)
        else:
            self.net = timm.create_model(timm_name, pretrained=True, num_classes=len(CLASSES), **kw)
        self.data_cfg = dict(size=size, vessel=False)

    def forward(self, x):
        return self.net(x)

    def extract(self, x):
        feat = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        return self.net.get_classifier()(feat), feat


def _hiera_at_size(timm_name, size):
    """Hiera checkpoints are 224px; bicubically resize the absolute position embedding."""
    src = timm.create_model(timm_name, pretrained=True, num_classes=len(CLASSES))
    net = timm.create_model(timm_name, pretrained=False, num_classes=len(CLASSES), img_size=size)
    sd = src.state_dict()
    pe = sd["pos_embed"]
    g_old = int(pe.shape[1] ** 0.5)
    g_new = int(net.pos_embed.shape[1] ** 0.5)
    pe = pe.reshape(1, g_old, g_old, -1).permute(0, 3, 1, 2)
    pe = F.interpolate(pe, size=(g_new, g_new), mode="bicubic", align_corners=False)
    sd["pos_embed"] = pe.permute(0, 2, 3, 1).reshape(1, g_new * g_new, -1)
    net.load_state_dict(sd)
    return net


def build_model(name):
    if name in BASELINES:
        return TimmClassifier(*BASELINES[name])
    if name.startswith("agl"):
        from aglretnet import build_aglretnet
        return build_aglretnet(name)
    raise ValueError(name)
