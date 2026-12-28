"""Shared helpers for the two defensive classifiers. Run from the project root."""
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 256

def setup():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if DEVICE.type == "cuda":
        # Avoid convolution algorithms that spill a large workspace into host RAM.
        torch.cuda.set_per_process_memory_fraction(.42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for name in ["models", "results", "examples"]:
        Path(name).mkdir(exist_ok=True)
    print("Seed", SEED, "| device", DEVICE, "| batch", BATCH)

def save_json(filename, data):
    Path(filename).write_text(json.dumps(data, indent=2, allow_nan=False,
        default=lambda x: x.tolist()), encoding="utf8")

def read_json(filename):
    return json.loads(Path(filename).read_text(encoding="utf8"))

def vocabulary(sequences):
    return {s: i for i, s in enumerate(sorted({t for row in sequences for t in row}), 2)}

def encode(rows, vocab, length):
    # 0 pads on the right, 1 represents unseen tokens.
    x = np.zeros((len(rows), length), dtype=np.int64)
    sizes = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        codes = [vocab.get(t, 1) for t in row[:length]]
        if not codes:
            raise ValueError(f"Empty sequence in row {i+1}")
        x[i, :len(codes)] = codes
        sizes[i] = len(codes)
    return torch.from_numpy(x), torch.from_numpy(sizes)

def best_threshold(y, scores):
    precision, recall, cutoffs = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cutoffs[np.argmax(f1[:-1])])

def metrics(y, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0,1]).ravel()
    return dict(AP=average_precision_score(y, scores), F1=2*tp/max(2*tp+fp+fn,1),
        precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), FPR=fp/max(fp+tn,1),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

@torch.inference_mode()
def score(model, data):
    x, sizes = data
    if not len(x):
        return np.empty(0)
    model.eval()
    dev = next(model.parameters()).device
    batches = []
    for i in range(0, len(x), BATCH):
        z = model(x[i:i+BATCH].to(dev), sizes[i:i+BATCH])
        batches.append(z.sigmoid().cpu())
    return torch.cat(batches).numpy()

def train(model, train_x, y, valid_x, valid_y, epochs=10, patience=2):
    model.to(DEVICE)
    x, sizes = train_x
    x = x.to(DEVICE)
    labels = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    weight = ((1-labels).sum()/labels.sum()).reshape(1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, stale, history = -1, 0, []
    for epoch in range(1, epochs+1):
        model.train()
        total = torch.zeros((), device=DEVICE)
        for idx in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            batch = idx.to(DEVICE)
            logits = model(x[batch], sizes[idx])
            loss = loss_fn(logits, labels[batch])
            loss.backward()
            opt.step()
            total += loss.detach()*len(idx)
        val = score(model, valid_x)
        ap = average_precision_score(valid_y, val)
        history.append(dict(epoch=epoch, loss=total.item()/len(y), AP=ap))
        print(f"Epoch {epoch:2}   train BCE {history[-1]['loss']:.5f}   validation AP {ap:.6f}", flush=True)
        if ap > best:
            best, stale, chosen = ap, 0, epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            threshold = best_threshold(valid_y, val)
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    print(f"Selected epoch {chosen}, validation F1 threshold {threshold:.7f}")
    return history, threshold, chosen

def curves(history, chosen, name):
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), layout="constrained")
    for ax, key, title, color in zip(axes, ["loss","AP"], ["Training loss (weighted BCE)", "Validation PR-AUC (AP)"], ["#19667A","#AA5125"]):
        ax.plot(frame.epoch, frame[key], color=color, marker="o", lw=2, ms=4)
        ax.axvline(chosen, ls="--", lw=1, color="#8595a1")
        ax.set(title=title, xlabel="Epoch", xticks=frame.epoch)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(f"results/{name}_curves.png", dpi=145)
    plt.show()

