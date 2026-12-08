"""Local LR sweep (no Modal / wandb): one (mode, lr) run per call, metrics written to JSON.

Same setup as main.py (SGD, batch 128, 10 epochs, width 512, kaiming init, ortho on hidden[1:]),
minus Jacobian dumps. Extra metric for backward mode: cosine between the update it applies and
the true gradient (all hidden weights), every COS_EVERY steps.

    uv run python motivation/lr_sweep.py --mode backward --lr 1e-3 --L 32 --device cuda:1
    uv run python motivation/lr_sweep.py --summary            # table of all finished runs
"""
import argparse, json, os, pickle, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import models
from models import MLP, OrthogonalizedMLP, AlphaResidualMLP, ORTHO_MODES, ALPHA_MODES
from monitor import shattered_gradient_stats, fixed_shatter_probe, representation_rank_stats

models.NS_DTYPE = torch.float16  # 2080 Ti: no bf16 tensor cores; fp16 is faster and more precise here

OUT = os.path.join(os.path.dirname(__file__), "lr_sweep_results")
COS_EVERY = 100
SHATTER_EVERY = 200


def load_cifar(device, root="/data/cifar10/cifar-10-batches-py"):
    def batches(names):
        xs, ys = [], []
        for n in names:
            with open(os.path.join(root, n), "rb") as f:
                d = pickle.load(f, encoding="bytes")
            xs.append(d[b"data"]); ys += d[b"labels"]
        x = torch.tensor(np.concatenate(xs), dtype=torch.float32, device=device) / 255.0  # == ToTensor()
        return x, torch.tensor(ys, device=device)
    return batches([f"data_batch_{i}" for i in range(1, 6)]), batches(["test_batch"])


def true_grad_cos(model, x, y):
    """cos(applied update, true gradient) over all hidden weights, for a backward-mode model."""
    def grads(ortho):
        saved = model.ortho_layers
        if not ortho:
            model.ortho_layers = frozenset()
        model.zero_grad()
        F.cross_entropy(model(x), y).backward()
        model.ortho_layers = saved
        return torch.cat([l.weight.grad.flatten() for l in model.hidden])
    g_true, g_used = grads(False), grads(True)
    model.zero_grad()
    return F.cosine_similarity(g_true, g_used, dim=0).item()


def train(mode, lr, L, device, epochs=10, batch_size=128, seed=0, c=1.0):
    torch.manual_seed(seed)
    (xtr, ytr), (xte, yte) = load_cifar(device)
    ortho = list(range(1, L)) if mode != "none" else []
    if mode == "none":
        model = MLP(L, "CIFAR10")
    elif mode in ALPHA_MODES:
        model = AlphaResidualMLP(L, "CIFAR10", realization=mode.removeprefix("alpha_"), c=c)
    else:
        model = OrthogonalizedMLP(L, "CIFAR10", ortho_layers=ortho, mode=mode)
    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    log = dict(mode=mode, lr=lr, L=L, c=c if mode in ALPHA_MODES else None, epochs=[], cos=[], shatter=[], rank=[], status="running")
    shatter_path, shatter_proj = fixed_shatter_probe(xte[:64].view(-1, 3, 32, 32), yte[:64], num_classes=10)
    tag = f"{mode}_c{c:g}" if mode in ALPHA_MODES else mode
    path = os.path.join(OUT, f"L{L}_{tag}_lr{lr:g}.json")
    step, t0 = 0, time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        tot, correct, n, ratios = 0.0, 0, 0, []
        for i in range(0, len(xtr), batch_size):
            idx = perm[i:i + batch_size]
            x, y = xtr[idx], ytr[idx]
            if mode == "backward" and step % COS_EVERY == 0:
                log["cos"].append((step, true_grad_cos(model, x, y)))
            if step % SHATTER_EVERY == 0:
                log["shatter"].append((step, shattered_gradient_stats(model, shatter_path, shatter_proj)))
                log["rank"].append((step, representation_rank_stats(model, xte[:256])))
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            for h in model.activations:
                h.retain_grad()
            loss.backward()
            g = [h.grad.norm().item() for h in (model.activations[0], model.activations[-1])]
            ratios.append(g[0] / (g[1] + 1e-30))
            model.activations.clear()
            opt.step()
            if not torch.isfinite(loss):
                log["status"] = "diverged"
                break
            tot += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
            step += 1
        model.eval()
        with torch.no_grad():
            test_acc = sum((model(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item()
                           for i in range(0, len(xte), 1000)) / len(xte)
        log["epochs"].append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), train_acc=correct / max(n, 1),
                                  test_acc=test_acc, grad_ratio_first_last=float(np.median(ratios)),
                                  minutes=(time.time() - t0) / 60,
                                  alphas=model.alphas.tolist() if mode in ALPHA_MODES else None))
        print(json.dumps(log["epochs"][-1]), flush=True)
        if log["status"] == "diverged":
            break
        with open(path, "w") as f:
            json.dump(log, f)
    if log["status"] == "running":
        log["status"] = "done"
    with open(path, "w") as f:
        json.dump(log, f)


def summary():
    rows = []
    for fn in sorted(f for f in os.listdir(OUT) if f.endswith(".json")):
        try:
            r = json.load(open(os.path.join(OUT, fn)))
        except json.JSONDecodeError:  # file mid-write by a running job
            continue
        e = r["epochs"][-1] if r["epochs"] else {}
        best = max((x["test_acc"] for x in r["epochs"]), default=float("nan"))
        cos = np.mean([c for _, c in r["cos"]]) if r["cos"] else float("nan")
        sh = r.get("shatter") or []
        sh1 = sh[-1][1].get("shatter/x/lag1", float("nan")) if sh else float("nan")
        tag = r["mode"] + (f"_c{r['c']:g}" if r.get("c") is not None else "")
        rows.append((tag, r["lr"], r["status"], len(r["epochs"]), e.get("train_loss", float("nan")),
                     e.get("train_acc", float("nan")), e.get("test_acc", float("nan")), best,
                     e.get("grad_ratio_first_last", float("nan")), cos, sh1))
    rows.sort()
    print(f"{'mode':26s} {'lr':>7s} {'status':9s} {'ep':>2s} {'trainloss':>9s} {'trainacc':>8s} "
          f"{'testacc':>7s} {'best':>6s} {'g1/gL':>8s} {'cos':>6s} {'x_lag1':>6s}")
    for m, lr, s, ep, tl, ta, te, b, gr, c, s1 in rows:
        print(f"{m:26s} {lr:7g} {s:9s} {ep:2d} {tl:9.4f} {ta:8.4f} {te:7.4f} {b:6.4f} {gr:8.3g} {c:6.3f} {s1:6.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["none", *ORTHO_MODES, *ALPHA_MODES])
    p.add_argument("--c", type=float, default=1.0,
                   help="alpha modes: alpha = c/L (analytical; learned init) or c (analytical_weak)")
    p.add_argument("--lr", type=float)
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    summary() if a.summary else train(a.mode, a.lr, a.L, a.device, a.epochs, c=a.c)
