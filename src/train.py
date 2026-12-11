"""Training engine for every model (baselines, AGL-RetNet and its ablation variants).

Usage: python train.py --model convnextv2_tiny [--epochs 20]
Outputs in results/runs/<model>/: best.pt, history.csv, test_preds.npz, metrics.json
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import BATCH_SIZE, EPOCHS, LR, NUM_WORKERS, RUNS_DIR, SEED, WARMUP_EPOCHS, WEIGHT_DECAY
from data import BalancedSampler, FundusDataset, load_split, worker_init
from metrics import classification_metrics, efficiency, to_builtin
from models import build_model


def default_loss(out, y):
    return F.cross_entropy(out, y, label_smoothing=0.1)


def logits_of(out):
    return out["logits"] if isinstance(out, dict) else out


@torch.no_grad()
def predict(model, loader, with_feats=False):
    model.eval()
    probs, ys, ids, feats, loss = [], [], [], [], 0.0
    for x, y, rid in loader:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if with_feats:
                logits, f = model.extract(x)
                feats.append(f.float().cpu())
            else:
                logits = logits_of(model(x))
        loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
        probs.append(logits.float().softmax(1).cpu())
        ys.append(y.cpu())
        ids += list(rid)
    out = dict(probs=torch.cat(probs).numpy(), y=torch.cat(ys).numpy(), ids=np.array(ids),
               loss=loss / len(loader.dataset))
    if with_feats:
        out["feats"] = torch.cat(feats).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap batches per epoch")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    out_dir = RUNS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model).cuda()
    cfg = model.data_cfg
    tr_df, va_df, te_df = load_split("train"), load_split("val"), load_split("test")
    mk = lambda df, train: FundusDataset(df, cfg["size"], train=train, vessel=cfg["vessel"])
    tr_loader = DataLoader(mk(tr_df, True), batch_size=args.batch, sampler=BalancedSampler(tr_df.y),
                           num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                           persistent_workers=True, worker_init_fn=worker_init,
                           multiprocessing_context="spawn")
    # spawn (not fork): forked workers deadlock on locks inherited from the CUDA/OpenMP parent
    ev = dict(batch_size=args.batch, num_workers=NUM_WORKERS, pin_memory=True, worker_init_fn=worker_init,
              multiprocessing_context="spawn", persistent_workers=True)
    va_loader = DataLoader(mk(va_df, False), **ev)
    te_loader = DataLoader(mk(te_df, False), **ev)

    loss_fn = getattr(model, "compute_loss", default_loss)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = args.limit or len(tr_loader)
    total, warm = args.epochs * steps_per_epoch, WARMUP_EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))

    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss, correct, seen = time.time(), 0.0, 0, 0
        for step, (x, y, _) in enumerate(tr_loader):
            if args.limit and step >= args.limit:
                break
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item() * len(y)
            correct += (logits_of(out).argmax(1) == y).sum().item()
            seen += len(y)
        val = predict(model, va_loader)
        vm = classification_metrics(val["y"], val["probs"])
        rec = dict(epoch=epoch, train_loss=run_loss / seen, train_acc=correct / seen,
                   val_loss=val["loss"], val_acc=vm["accuracy"], val_f1=vm["f1_macro"],
                   lr=opt.param_groups[0]["lr"], time_s=time.time() - t0)
        history.append(rec)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if vm["f1_macro"] > best_f1:
            best_f1 = vm["f1_macro"]
            torch.save(model.state_dict(), out_dir / "best.pt")
        print(f"[{args.model}] ep {epoch:02d} loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} "
              f"| val loss {rec['val_loss']:.4f} acc {rec['val_acc']:.4f} f1 {rec['val_f1']:.4f} "
              f"| {rec['time_s']:.0f}s", flush=True)

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cuda"))
    test = predict(model, te_loader, with_feats=True)
    np.savez(out_dir / "test_preds.npz", probs=test["probs"], y=test["y"], ids=test["ids"], feats=test["feats"])
    metrics = classification_metrics(test["y"], test["probs"])
    metrics.update(efficiency(model, 4 if cfg["vessel"] else 3, cfg["size"]))
    metrics.update(model=args.model, best_val_f1=best_f1, epochs=args.epochs,
                   train_time_min=sum(h["time_s"] for h in history) / 60)
    json.dump(to_builtin(metrics), open(out_dir / "metrics.json", "w"), indent=2)
    print(f"[{args.model}] TEST acc {metrics['accuracy']:.4f} f1 {metrics['f1_macro']:.4f} "
          f"auc {metrics['auc_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
