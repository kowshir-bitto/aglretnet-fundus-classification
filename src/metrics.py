"""Classification metrics and efficiency measurement shared by training and reporting."""
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from torch.utils.flop_counter import FlopCounterMode

from config import CLASSES


def classification_metrics(y, probs):
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    spec = tn / (tn + cm.sum(0) - np.diag(cm))
    auc = [roc_auc_score(y == c, probs[:, c]) for c in range(len(CLASSES))]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": p.mean(),
        "recall_macro": r.mean(),
        "f1_macro": f.mean(),
        "f1_weighted": f1_score(y, pred, average="weighted"),
        "specificity_macro": spec.mean(),
        "auc_macro": float(np.mean(auc)),
        "kappa": cohen_kappa_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "per_class": {
            c: dict(precision=p[i], recall=r[i], f1=f[i], specificity=spec[i], auc=auc[i], support=int(s[i]))
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def efficiency(model, in_ch, size, device="cuda", runs=50):
    model.eval()
    x = torch.randn(1, in_ch, size, size, device=device)
    params = sum(p.numel() for p in model.parameters())
    with FlopCounterMode(display=False) as fc:
        model(x)
    flops = fc.get_total_flops() / 2  # report multiply-accumulates as GFLOPs convention
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            model(x)
        torch.cuda.synchronize()
    return {"params_M": params / 1e6, "gflops": flops / 1e9,
            "latency_ms": (time.perf_counter() - t) / runs * 1000}


def to_builtin(o):
    if isinstance(o, dict):
        return {k: to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o
