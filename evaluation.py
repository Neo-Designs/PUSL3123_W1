"""
evaluation.py - shared evaluation and analysis toolkit for PUSL3123 W1 (CIFAR-10).

Every exercise notebook imports this module AFTER the team's shared starter cells, so that
all four exercises report the same metrics, in the same format, with the same plot style.

Design rules
------------
* Nothing in this module changes how a model is trained. Functions only read models,
  data and gradients. The one training helper (`make_train_loader`) reproduces the shared
  starter's `get_dataloaders` exactly, but lets the shuffle seed vary for the extra-seed runs.
* No function draws from the global random number generators (dummy inputs are zeros, and
  sub-sampling uses its own seeded generator), so calling an analysis between two training
  runs can never change the second run.
* Every metric is computed from predictions on the full evaluation set, never from a sample.

Lecture links are given in each docstring (L2/L3 = metrics, regularisation; L4 = optimisation;
L5 = CNNs; L7 = unsupervised / PCA).
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------------------
# Plot style: one colour per model family across the whole report (presentation criterion)
# --------------------------------------------------------------------------------------
COLORS: Dict[str, str] = {
    "MLP": "#8c6bb1",
    "CNN": "#257de0",
    "A: Baseline": "#3a3a3a",
    "B: Dropout": "#257de0",
    "C: Augmentation": "#00a888",
    "D: Combined": "#f47230",
    "width": "#257de0",
    "depth": "#f47230",
    "train": "#3a3a3a",
    "val": "#00a888",
    "test": "#1f3a68",
}


def setup_style() -> None:
    """Apply the shared matplotlib style used for every report figure."""
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 9, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save_fig(fig, path: str, show: bool = True) -> None:
    """Save a figure at report quality (300 dpi PNG) and optionally display it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Files: results contract shared by all notebooks
# --------------------------------------------------------------------------------------
def save_json(obj, path: str) -> None:
    """Write JSON with numpy/torch scalars converted to plain Python numbers."""
    def _convert(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, torch.Tensor):
            return o.item() if o.numel() == 1 else o.tolist()
        raise TypeError(f"Not JSON serialisable: {type(o)}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_convert)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def upsert_rows(path: str, rows: List[dict], key_cols: Sequence[str]) -> pd.DataFrame:
    """Append rows to a CSV, replacing any existing rows with the same key (safe re-runs)."""
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        keys = new[list(key_cols)].astype(str).agg("|".join, axis=1)
        old_keys = old[list(key_cols)].astype(str).agg("|".join, axis=1)
        old = old[~old_keys.isin(set(keys))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


# --------------------------------------------------------------------------------------
# Data loaders
# --------------------------------------------------------------------------------------
def make_train_loader(dataset: Dataset, batch_size: int, seed: int) -> DataLoader:
    """Training loader identical to the starter's `get_dataloaders`, with a chosen shuffle seed.

    With seed = 42 this produces exactly the same batch order as `get_dataloaders`, so the
    official runs are unchanged; seeds 43/44 are used only for the labelled extra-seed runs.
    `num_workers=0` is kept on purpose: worker processes would change the augmentation
    random stream and break reproduction of the official numbers.
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def make_eval_loader(dataset: Dataset, batch_size: int = 256) -> DataLoader:
    """Evaluation-only loader. No shuffling and no randomness, so extra workers are safe."""
    workers = 2 if torch.cuda.is_available() else 0
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------------------
# Predictions and core metrics (L2, L3)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device) -> Dict[str, np.ndarray]:
    """Run a model in eval mode over a loader; return logits, probabilities, predictions, labels."""
    model.eval()
    logits, labels = [], []
    for images, y in loader:
        logits.append(model(images.to(device)).float().cpu())
        labels.append(y.cpu())
    logits_t = torch.cat(logits)
    labels_t = torch.cat(labels)
    probs_t = F.softmax(logits_t, dim=1)
    return {"logits": logits_t.numpy(), "probs": probs_t.numpy(),
            "preds": probs_t.argmax(1).numpy(), "labels": labels_t.numpy()}


def accuracy_ci(correct: int, n: int, z: float = 1.96):
    """Wilson score 95% confidence interval for an accuracy, in percent.

    Used so that every headline accuracy carries its sampling uncertainty (L3: variance of
    performance estimates). Wilson is preferred to the normal approximation near 0 or 100%.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = correct / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return 100 * (centre - half), 100 * (centre + half)


def topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Percentage of samples whose true class is among the k highest scores (L5, AlexNet top-5)."""
    topk = np.argsort(-probs, axis=1)[:, :k]
    return 100.0 * float(np.mean([labels[i] in topk[i] for i in range(len(labels))]))


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class (L3)."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def classification_report_full(out: Dict[str, np.ndarray], class_names: Sequence[str]):
    """Every classification metric taught in L2/L3 (+ top-k from L5) from one prediction set.

    Returns (summary dict, per-class DataFrame). Precision = TP / (TP + FP),
    recall = TP / (TP + FN), F1 = harmonic mean of the two; macro = unweighted mean over
    classes, weighted = mean weighted by class support.
    """
    labels, preds, probs, logits = out["labels"], out["preds"], out["probs"], out["logits"]
    n_classes = len(class_names)
    cm = confusion_matrix(labels, preds, n_classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    correct = int(tp.sum())
    n = int(len(labels))
    ci_low, ci_high = accuracy_ci(correct, n)
    ce = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels).long()).item())
    w = support / support.sum()
    summary = {
        "n": n, "accuracy": 100.0 * correct / n, "error_rate": 100.0 * (n - correct) / n,
        "acc_ci_low": ci_low, "acc_ci_high": ci_high,
        "macro_precision": float(100 * precision.mean()), "macro_recall": float(100 * recall.mean()),
        "macro_f1": float(100 * f1.mean()),
        "weighted_precision": 100 * float((precision * w).sum()),
        "weighted_recall": 100 * float((recall * w).sum()),
        "weighted_f1": 100 * float((f1 * w).sum()),
        "top2_acc": topk_accuracy(probs, labels, 2), "top3_acc": topk_accuracy(probs, labels, 3),
        "cross_entropy": ce,
    }
    per_class = pd.DataFrame({
        "class": list(class_names), "support": support.astype(int),
        "precision": 100 * precision, "recall": 100 * recall, "f1": 100 * f1,
    }).set_index("class")
    return summary, per_class


def mcnemar(labels: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """McNemar's paired test: do two models make significantly different errors on the same set?

    b = A right & B wrong, c = A wrong & B right. Uses the exact binomial test when b + c < 25,
    otherwise the chi-square statistic with continuity correction (McNemar, 1947).
    """
    a_ok = pred_a == labels
    b_ok = pred_b == labels
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    if b + c < 25:
        k = min(b, c)
        p = sum(math.comb(b + c, i) for i in range(0, k + 1)) / 2 ** (b + c)
        return {"b": b, "c": c, "statistic": float(k), "p_value": min(1.0, 2 * p)}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = math.erfc(math.sqrt(stat / 2))        # survival function of chi-square with 1 dof
    return {"b": b, "c": c, "statistic": stat, "p_value": p}


def calibration(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15):
    """Expected calibration error (ECE, %) and per-bin data for a reliability diagram.

    ECE = sum over confidence bins of (bin share) x |accuracy - mean confidence| (Guo et al., 2017).
    """
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            acc, c = correct[mask].mean(), conf[mask].mean()
            ece += mask.mean() * abs(acc - c)
            rows.append({"bin_low": lo, "bin_high": hi, "count": int(mask.sum()),
                         "accuracy": acc, "confidence": c})
    return 100.0 * ece, pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Loss / accuracy evaluation in the notebooks' own format
# --------------------------------------------------------------------------------------
@torch.no_grad()
def loss_and_accuracy(model: nn.Module, loader: DataLoader, device) -> tuple:
    """Mean cross-entropy and accuracy (%), identical arithmetic to the notebooks' `evaluate`."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, total_correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += loss_fn(outputs, labels).item() * labels.size(0)
        total_correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, 100.0 * total_correct / total


# --------------------------------------------------------------------------------------
# Model complexity (L5: Canziani et al., 2016; VGG receptive-field argument)
# --------------------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_trainable_layers(model: nn.Module) -> int:
    """Number of modules that own trainable parameters (Conv2d, Linear, BatchNorm...)."""
    return sum(1 for m in model.modules() if any(p.requires_grad for p in m.parameters(recurse=False)))


@torch.no_grad()
def count_macs(model: nn.Module, input_shape=(3, 32, 32), device="cpu") -> int:
    """Multiply-accumulate operations for ONE image through every Conv2d and Linear layer.

    Counted with forward hooks on a zero input (zeros, so no random numbers are drawn).
    Conv2d: out_elements x (in_channels / groups) x kH x kW. Linear: in_features x out_features.
    Pooling and ReLU are ignored (they have no multiply-accumulates).
    """
    total = [0]

    def conv_hook(m, inp, out):
        kh, kw = m.kernel_size
        total[0] += out.numel() * (m.in_channels // m.groups) * kh * kw

    def linear_hook(m, inp, out):
        total[0] += m.in_features * m.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    model(torch.zeros(1, *input_shape, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(total[0])


def benchmark(model: nn.Module, device, input_shape=(3, 32, 32), batch_size: int = 64,
              warmup: int = 20, iters: int = 100) -> Dict[str, float]:
    """Pure compute time per batch (ms), with data already on the device.

    Unlike epoch wall time, this excludes CPU data loading, so it reflects model complexity.
    The model is deep-copied so its weights and optimiser state are untouched; the input is
    zeros (no random numbers drawn). `torch.cuda.synchronize` makes the GPU timings honest.
    """
    m = copy.deepcopy(model).to(device)
    x = torch.zeros(batch_size, *input_shape, device=device)
    y = torch.zeros(batch_size, dtype=torch.long, device=device)
    loss_fn = nn.CrossEntropyLoss()
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def train_step():
        m.zero_grad(set_to_none=True)
        loss_fn(m(x), y).backward()

    m.train()
    for _ in range(warmup):
        train_step()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        train_step()
    sync()
    train_ms = 1000 * (time.perf_counter() - t0) / iters

    m.eval()
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            m(x)
        sync()
    infer_ms = 1000 * (time.perf_counter() - t0) / iters
    del m
    return {"train_ms_per_batch": train_ms, "infer_ms_per_batch": infer_ms}


def receptive_field(module_seq: Iterable[nn.Module]) -> List[dict]:
    """Receptive field after each Conv2d / MaxPool2d in a sequential feature extractor.

    r_out = r_in + (k - 1) * j_in ; j_out = j_in * s  (j = cumulative stride, "jump").
    Shows why two stacked 3x3 convs see 5x5 pixels with fewer weights than one 5x5 (VGG, L5).
    """
    r, j, rows, idx = 1, 1, [], 0
    for m in module_seq:
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d)):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride if isinstance(m.stride, int) else m.stride[0]
            r = r + (k - 1) * j
            j = j * s
            idx += 1
            rows.append({"layer": f"{idx}: {m.__class__.__name__}", "kernel": k, "stride": s,
                         "receptive_field": r, "jump": j})
    return rows


# --------------------------------------------------------------------------------------
# Gradient flow (L4: vanishing gradients, Xavier initialisation)
# --------------------------------------------------------------------------------------
class GradNormLogger:
    """Records the L2 norm of each weight tensor's gradient after `loss.backward()`.

    Call `record(model)` once per batch (between backward and optimizer.step). It only READS
    `.grad`, so training results are identical with or without the logger. `end_epoch()`
    stores the mean norm per layer for that epoch.
    """

    def __init__(self):
        self._batch: Dict[str, List[float]] = {}
        self.epochs: List[Dict[str, float]] = []

    def record(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if p.grad is not None and name.endswith("weight"):
                self._batch.setdefault(name, []).append(p.grad.detach().norm(2).item())

    def end_epoch(self) -> None:
        self.epochs.append({k: float(np.mean(v)) for k, v in self._batch.items()})
        self._batch = {}

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.epochs)
        df.index = np.arange(1, len(df) + 1)
        df.index.name = "epoch"
        return df


# --------------------------------------------------------------------------------------
# Generalisation helpers (L3)
# --------------------------------------------------------------------------------------
def gap_summary(clean_train_acc: float, val_acc: float, test_acc: float) -> Dict[str, float]:
    """Generalisation gap R(f) - R'(f) expressed as accuracy differences (L3)."""
    return {"gap_train_test": clean_train_acc - test_acc, "gap_train_val": clean_train_acc - val_acc}


def fit_diagnosis(clean_train_acc: float, test_acc: float, high_train: float = 90.0,
                  big_gap: float = 10.0) -> str:
    """Plain-language bias-variance label, with the thresholds stated so the rule is transparent."""
    gap = clean_train_acc - test_acc
    if clean_train_acc < high_train and gap < big_gap:
        return "underfitting / high bias (training accuracy itself is limited)"
    if gap >= big_gap:
        return "overfitting / high variance (large train-test gap)"
    return "good fit (high training accuracy, small gap)"


# --------------------------------------------------------------------------------------
# Robustness: invariance tests (L5 slide: CNNs are not truly translation/rotation invariant)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def accuracy_under_transform(model: nn.Module, loader: DataLoader, device,
                             fn: Callable[[torch.Tensor], torch.Tensor]) -> float:
    """Accuracy (%) after applying a deterministic transform `fn` to every (normalised) batch."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images = fn(images.to(device))
        correct += (model(images).argmax(1).cpu() == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def shift_fn(pixels: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Translate right and down by `pixels`, filling the uncovered border with 0 (= mid-grey
    after the starter's Normalize((0.5,)*3, (0.5,)*3))."""
    def fn(x):
        if pixels == 0:
            return x
        out = torch.zeros_like(x)
        out[..., pixels:, pixels:] = x[..., :-pixels, :-pixels]
        return out
    return fn


def rotate_fn(degrees: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """Rotate every image by a fixed angle (fill 0 = mid-grey in normalised space)."""
    from torchvision.transforms import functional as TF

    def fn(x):
        return x if degrees == 0 else TF.rotate(x, degrees, fill=0.0)
    return fn


# --------------------------------------------------------------------------------------
# Representations (L5 Zeiler & Fergus; L5 nearest neighbours; L7 PCA; L3 cluster compactness)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def extract_features(feature_fn: Callable[[torch.Tensor], torch.Tensor], loader: DataLoader,
                     device, max_items: Optional[int] = None):
    """Collect penultimate-layer features. `feature_fn(images) -> (batch, d)` tensor."""
    feats, labels, seen = [], [], 0
    for images, y in loader:
        feats.append(feature_fn(images.to(device)).flatten(1).float().cpu())
        labels.append(y)
        seen += len(y)
        if max_items is not None and seen >= max_items:
            break
    f = torch.cat(feats).numpy()
    l = torch.cat(labels).numpy()
    if max_items is not None:
        f, l = f[:max_items], l[:max_items]
    return f, l


def pca_2d(features: np.ndarray) -> tuple:
    """Project features onto their first two principal components (SVD of centred data, L7).
    Returns (points, explained_variance_ratio of the two components)."""
    x = features - features.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    var = s ** 2
    return x @ vt[:2].T, var[:2] / var.sum()


def silhouette(features: np.ndarray, labels: np.ndarray, sample: int = 2000, seed: int = 0) -> float:
    """Mean silhouette score (-1..1) of class clusters on a fixed random sample.

    a = mean distance to own class, b = mean distance to nearest other class,
    s = (b - a) / max(a, b). Higher = tighter, better-separated classes (L3: cluster compactness).
    Uses its own seeded generator, so global random state is untouched.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(labels), size=min(sample, len(labels)), replace=False)
    x, y = features[idx].astype(np.float64), labels[idx]
    sq = (x ** 2).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0))
    classes = np.unique(y)
    s = np.zeros(len(y))
    for i in range(len(y)):
        same = (y == y[i])
        same[i] = False
        if same.sum() == 0:
            continue
        a = d[i, same].mean()
        b = min(d[i, y == c].mean() for c in classes if c != y[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


def nearest_neighbours(query: np.ndarray, bank: np.ndarray, k: int = 5) -> np.ndarray:
    """Indices of the k nearest bank vectors (Euclidean) for each query vector (L5 AlexNet slide)."""
    q2 = (query ** 2).sum(1)[:, None]
    b2 = (bank ** 2).sum(1)[None, :]
    d = q2 + b2 - 2 * query @ bank.T
    return np.argsort(d, axis=1)[:, :k]


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def denorm(img: torch.Tensor) -> np.ndarray:
    """Undo the starter's Normalize((0.5,)*3, (0.5,)*3) for display: [-1, 1] -> [0, 1], HWC."""
    return (img.detach().cpu() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_learning_curves(history: pd.DataFrame, title: str, path: str, color: str = None) -> None:
    """Training vs validation loss and accuracy per epoch; minimum validation loss marked (L3)."""
    h = history.sort_values("epoch")
    e_min = int(h.loc[h["val_loss"].idxmin(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["epoch"], h["train_loss"], "o-", ms=3, color=COLORS["train"], label="Training loss")
    axes[0].plot(h["epoch"], h["val_loss"], "s--", ms=3, color=COLORS["val"], label="Validation loss")
    axes[0].axvline(e_min, color="gray", ls=":", label=f"Min val loss (epoch {e_min})")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].plot(h["epoch"], h["train_acc_running"], "o-", ms=3, color=COLORS["train"],
                 label="Training accuracy (running)")
    axes[1].plot(h["epoch"], h["val_acc"], "s--", ms=3, color=COLORS["val"], label="Validation accuracy")
    axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(h["epoch"])
        ax.legend()
    fig.suptitle(title, y=1.02)
    save_fig(fig, path)


def plot_confusion(labels: np.ndarray, preds: np.ndarray, class_names: Sequence[str],
                   title: str, path: str) -> np.ndarray:
    """Raw counts (left) and row-normalised recall % (right) confusion matrices (L3)."""
    n = len(class_names)
    cm = confusion_matrix(labels, preds, n)
    cm_pct = 100 * cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, mat, fmt, sub in [(axes[0], cm, "d", "counts"), (axes[1], cm_pct, ".0f", "% of true class")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{title} ({sub})")
        ax.grid(False)
        thresh = mat.max() / 2
        for i in range(n):
            for j in range(n):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=7.5,
                        color="white" if mat[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, path)
    return cm


def plot_per_class(per_class_frames: Dict[str, pd.DataFrame], metric: str, title: str, path: str,
                   colors: Optional[Dict[str, str]] = None) -> None:
    """Grouped bars of one per-class metric (e.g. recall) for several models."""
    names = list(per_class_frames)
    classes = list(per_class_frames[names[0]].index)
    x = np.arange(len(classes))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, name in enumerate(names):
        vals = per_class_frames[name][metric].values
        ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=name,
               color=(colors or COLORS).get(name))
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel(f"{metric.capitalize()} (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend(ncol=min(4, len(names)))
    ax.grid(axis="x", visible=False)
    save_fig(fig, path)


def plot_misclassified(dataset: Dataset, out: Dict[str, np.ndarray], class_names: Sequence[str],
                       title: str, path: str, n: int = 16) -> None:
    """The n most confidently wrong predictions: where and how the model fails."""
    wrong = np.where(out["preds"] != out["labels"])[0]
    conf = out["probs"][wrong, out["preds"][wrong]]
    top = wrong[np.argsort(-conf)[:n]]
    cols = 8
    rows = int(math.ceil(len(top) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, top):
        img, _ = dataset[int(i)]
        ax.imshow(denorm(img))
        ax.set_title(f"T: {class_names[out['labels'][i]]}\nP: {class_names[out['preds'][i]]} "
                     f"({100 * out['probs'][i, out['preds'][i]]:.0f}%)", fontsize=7.5, color="#b00020")
    fig.suptitle(title, y=1.01)
    save_fig(fig, path)


def plot_conv_filters(weight: torch.Tensor, title: str, path: str) -> None:
    """Show first-layer RGB kernels, each min-max scaled to [0, 1] (L5, Krizhevsky et al. Fig. 3)."""
    w = weight.detach().cpu()
    n = w.shape[0]
    cols = 8
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.1))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for k, ax in zip(range(n), np.atleast_1d(axes).flat):
        f = w[k]
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        ax.imshow(f.permute(1, 2, 0).numpy(), interpolation="nearest")
    fig.suptitle(title, y=1.02)
    save_fig(fig, path)


def plot_feature_maps(maps: torch.Tensor, title: str, path: str, n: int = 16) -> None:
    """First n channels of one image's activation maps (batch dim removed)."""
    maps = maps.detach().cpu()
    n = min(n, maps.shape[0])
    cols = 8
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.25))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for k, ax in zip(range(n), np.atleast_1d(axes).flat):
        ax.imshow(maps[k].numpy(), cmap="viridis")
        ax.set_title(f"ch {k}", fontsize=7)
    fig.suptitle(title, y=1.02)
    save_fig(fig, path)


def plot_pca(points_by_model: Dict[str, tuple], class_names: Sequence[str], path: str,
             suptitle: str) -> None:
    """Side-by-side 2-D PCA scatter plots. Values: (points, labels, explained_ratio, silhouette)."""
    k = len(points_by_model)
    fig, axes = plt.subplots(1, k, figsize=(6 * k, 5))
    cmap = plt.get_cmap("tab10")
    for ax, (name, (pts, labels, ratio, sil)) in zip(np.atleast_1d(axes), points_by_model.items()):
        for c in range(len(class_names)):
            m = labels == c
            ax.scatter(pts[m, 0], pts[m, 1], s=4, alpha=0.5, color=cmap(c), label=class_names[c])
        ax.set_title(f"{name}: PC1+PC2 explain {100 * ratio.sum():.1f}% | silhouette {sil:.3f}")
        ax.set_xlabel("Principal component 1")
        ax.set_ylabel("Principal component 2")
    np.atleast_1d(axes)[-1].legend(markerscale=3, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle(suptitle, y=1.02)
    save_fig(fig, path)


def plot_reliability(cal_frames: Dict[str, tuple], path: str, title: str) -> None:
    """Reliability diagram: accuracy vs confidence per bin; the diagonal = perfect calibration."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="Perfect calibration")
    for name, (ece, df) in cal_frames.items():
        ax.plot(df["confidence"], df["accuracy"], "o-", ms=4, color=COLORS.get(name),
                label=f"{name} (ECE {ece:.2f}%)")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save_fig(fig, path)


def seed_table(df: pd.DataFrame, group: str, metrics: Sequence[str]) -> pd.DataFrame:
    """Mean +/- standard deviation over seeds for each group (L3: variance of estimates)."""
    g = df.groupby(group)[list(metrics)]
    out = g.mean().round(2).astype(str) + " ± " + g.std(ddof=1).round(2).astype(str)
    out["n_seeds"] = df.groupby(group).size()
    return out


# --------------------------------------------------------------------------------------
# Experiment runner: one consistent, resumable procedure for every training run
# --------------------------------------------------------------------------------------
class ExperimentRunner:
    """Runs, evaluates, saves and (after a Colab disconnect) resumes training runs.

    Team rules it enforces (see team guide):
    * `set_seed(seed)` immediately before building the loaders and the model;
    * for the official seed (42) the loaders come from the starter's own `get_dataloaders`;
    * `nn.CrossEntropyLoss()` + `torch.optim.Adam(lr=LEARNING_RATE)`;
    * the test set is evaluated once per run, after training, and never used for any choice.

    The training step itself is NOT hidden here: each notebook passes in its own visible
    `train_one_epoch` and `evaluate` functions (the team's standard 5-step update).
    """

    def __init__(self, exercise: str, *, set_seed, get_dataloaders, train_one_epoch, evaluate,
                 clean_train_data, aug_train_data, train_indices, val_dataset, test_dataset,
                 class_names, batch_size, learning_rate, epochs, device, official_seed=42,
                 out_dir="outputs"):
        from torch.utils.data import Subset
        self.Subset = Subset
        self.ex = exercise
        self.set_seed, self.get_dataloaders = set_seed, get_dataloaders
        self.train_one_epoch, self.evaluate = train_one_epoch, evaluate
        self.clean_train_data, self.aug_train_data = clean_train_data, aug_train_data
        self.train_indices = list(train_indices)
        self.val_dataset, self.test_dataset = val_dataset, test_dataset
        self.class_names = list(class_names)
        self.batch_size, self.lr, self.epochs = batch_size, learning_rate, epochs
        self.device, self.official_seed = device, official_seed
        self.out_dir = out_dir
        self.weights_dir = os.path.join(out_dir, "weights")
        self.preds_dir = os.path.join(out_dir, "preds")
        for d in (out_dir, self.weights_dir, self.preds_dir):
            os.makedirs(d, exist_ok=True)
        self.history_csv = os.path.join(out_dir, f"{exercise}_history.csv")
        self.summary_csv = os.path.join(out_dir, f"{exercise}_summary.csv")
        # Clean, unshuffled view of the SAME training images - evaluation only (gap metric).
        self.clean_train_eval_loader = make_eval_loader(Subset(clean_train_data, self.train_indices))

    # -- helpers -------------------------------------------------------------------------
    def _tag(self, name: str, seed: int) -> str:
        safe = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
        return f"{self.ex}_{safe}_seed{seed}"

    def loaders(self, use_augmentation: bool, seed: int, train_dataset=None, test_dataset=None,
                val_dataset=None):
        """(train, val, test) loaders. Official seed + default data -> the starter's get_dataloaders."""
        if seed == self.official_seed and train_dataset is None and test_dataset is None and val_dataset is None:
            return self.get_dataloaders(use_augmentation=use_augmentation)
        if train_dataset is None:
            view = self.aug_train_data if use_augmentation else self.clean_train_data
            train_dataset = self.Subset(view, self.train_indices)
        train_loader = make_train_loader(train_dataset, self.batch_size, seed)
        val_loader = DataLoader(val_dataset if val_dataset is not None else self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset if test_dataset is not None else self.test_dataset,
                                 batch_size=self.batch_size, shuffle=False, num_workers=0)
        return train_loader, val_loader, test_loader

    def is_done(self, name: str, seed: int) -> bool:
        tag = self._tag(name, seed)
        if not (os.path.exists(os.path.join(self.weights_dir, tag + ".pt"))
                and os.path.exists(os.path.join(self.preds_dir, tag + ".npz"))
                and os.path.exists(self.summary_csv)):
            return False
        s = pd.read_csv(self.summary_csv)
        return bool(((s["run"] == name) & (s["seed"] == seed)).any())

    # -- main entry point ----------------------------------------------------------------
    def run(self, name: str, build_model: Callable[[], nn.Module], *, use_augmentation: bool = False,
            seed: Optional[int] = None, epochs: Optional[int] = None, train_dataset=None,
            val_dataset=None, test_dataset=None, clean_train_loader=None, grad_logger: Optional[GradNormLogger] = None,
            extra: Optional[dict] = None, force: bool = False, verbose: bool = True) -> dict:
        """Train (or reload) one configuration and return a dict with model, history, summary,
        test predictions and per-class table. Results are written to outputs/ after the run."""
        seed = self.official_seed if seed is None else seed
        epochs = self.epochs if epochs is None else epochs
        tag = self._tag(name, seed)
        w_path = os.path.join(self.weights_dir, tag + ".pt")
        best_path = os.path.join(self.weights_dir, tag + "_best_val_loss.pt")
        p_path = os.path.join(self.preds_dir, tag + ".npz")

        if not force and grad_logger is None and self.is_done(name, seed):
            # Resume: reload instead of retraining (saves Colab time after a disconnect).
            model = build_model().to(self.device)
            model.load_state_dict(torch.load(w_path, map_location=self.device))
            hist = pd.read_csv(self.history_csv)
            hist = hist[(hist["run"] == name) & (hist["seed"] == seed)].sort_values("epoch")
            summ = pd.read_csv(self.summary_csv)
            summary = summ[(summ["run"] == name) & (summ["seed"] == seed)].iloc[0].to_dict()
            z = np.load(p_path)
            out = {k: z[k] for k in z.files}
            per_class = classification_report_full(out, self.class_names)[1]
            if verbose:
                print(f"[resume] {name} (seed {seed}) loaded from {w_path}")
            return {"model": model, "history": hist, "summary": summary, "test_out": out,
                    "per_class": per_class, "best_state_path": best_path}

        # 1) Fresh seed, fresh loaders, fresh model - exactly the team procedure.
        self.set_seed(seed)
        train_loader, val_loader, test_loader = self.loaders(use_augmentation, seed, train_dataset, test_dataset, val_dataset)
        model = build_model().to(self.device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        if verbose:
            print(f"\n=== {self.ex} | {name} | seed {seed} | augmentation {use_augmentation} | "
                  f"params {count_params(model):,} | epochs {epochs} ===")

        # 2) Train, recording every epoch; keep a copy of the minimum-validation-loss weights
        #    (copying weights draws no random numbers, so training is unaffected).
        rows, best_loss, best_state, best_epoch = [], float("inf"), None, 0
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        for epoch in range(1, epochs + 1):
            lr_used = optimizer.param_groups[0]["lr"]
            sync()
            t0 = time.perf_counter()
            if grad_logger is None:
                tr_loss, tr_acc = self.train_one_epoch(model, train_loader, loss_fn, optimizer)
            else:
                tr_loss, tr_acc = self.train_one_epoch(model, train_loader, loss_fn, optimizer,
                                                       grad_logger=grad_logger)
                grad_logger.end_epoch()
            sync()
            secs = time.perf_counter() - t0
            v_loss, v_acc = self.evaluate(model, val_loader, loss_fn)
            rows.append({"exercise": self.ex, "run": name, "seed": seed, "epoch": epoch,
                         "train_loss": tr_loss, "train_acc_running": tr_acc, "val_loss": v_loss,
                         "val_acc": v_acc, "lr": lr_used, "epoch_seconds": secs})
            if v_loss < best_loss:
                best_loss, best_epoch = v_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:5.2f}% | "
                      f"Val Loss: {v_loss:.4f} | Val Acc: {v_acc:5.2f}% | {secs:5.1f}s")
        hist = pd.DataFrame(rows)

        # 3) Evaluate the FINAL model (team convention): clean train, test (once), early-stopped copy.
        # Gap metric always uses CLEAN training images (pass clean_train_loader for custom data).
        ctl = clean_train_loader if clean_train_loader is not None else self.clean_train_eval_loader
        ct_loss, ct_acc = loss_and_accuracy(model, ctl, self.device)
        out = predict(model, make_eval_loader(test_loader.dataset), self.device)
        rep, per_class = classification_report_full(out, self.class_names)
        final_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        es_out = predict(model, make_eval_loader(test_loader.dataset), self.device)
        model.load_state_dict(final_state)

        last = hist.iloc[-1]
        best_acc_row = hist.loc[hist["val_acc"].idxmax()]
        summary = {
            "exercise": self.ex, "run": name, "seed": seed, "epochs": epochs,
            "augmentation": use_augmentation,
            "trainable_layers": count_trainable_layers(model), "params": count_params(model),
            "macs": count_macs(model, tuple(next(iter(test_loader))[0].shape[1:]), self.device),
            "final_train_loss": last["train_loss"], "final_train_acc_running": last["train_acc_running"],
            "clean_train_loss": ct_loss, "clean_train_acc": ct_acc,
            "final_val_loss": last["val_loss"], "final_val_acc": last["val_acc"],
            "best_val_acc": best_acc_row["val_acc"], "best_val_acc_epoch": int(best_acc_row["epoch"]),
            "min_val_loss": best_loss, "min_val_loss_epoch": best_epoch,
            "test_loss": rep["cross_entropy"], "test_acc": rep["accuracy"],
            "test_acc_ci_low": rep["acc_ci_low"], "test_acc_ci_high": rep["acc_ci_high"],
            "test_error_rate": rep["error_rate"],
            "macro_precision": rep["macro_precision"], "macro_recall": rep["macro_recall"],
            "macro_f1": rep["macro_f1"], "weighted_f1": rep["weighted_f1"],
            "top2_acc": rep["top2_acc"], "top3_acc": rep["top3_acc"],
            "early_stopped_test_acc": 100.0 * float((es_out["preds"] == es_out["labels"]).mean()),
            "avg_epoch_seconds": hist["epoch_seconds"].mean(),
        }
        summary.update(gap_summary(ct_acc, summary["final_val_acc"], summary["test_acc"]))
        summary["fit_diagnosis"] = fit_diagnosis(ct_acc, summary["test_acc"])
        if extra:
            summary.update(extra)

        # 4) Save everything immediately (a disconnect never loses a finished run).
        torch.save(final_state, w_path)
        torch.save(best_state, best_path)
        np.savez_compressed(p_path, **out)
        per_class.to_csv(os.path.join(self.out_dir, f"{tag}_per_class.csv"))
        upsert_rows(self.history_csv, rows, ["run", "seed", "epoch"])
        all_summ = upsert_rows(self.summary_csv, [summary], ["run", "seed"])
        save_json(all_summ.to_dict(orient="records"), os.path.join(self.out_dir, f"{self.ex}_summary.json"))
        if verbose:
            print(f"--> clean train {ct_acc:.2f}% | val {summary['final_val_acc']:.2f}% | test "
                  f"{summary['test_acc']:.2f}% [{summary['test_acc_ci_low']:.2f}, {summary['test_acc_ci_high']:.2f}]"
                  f" | macro-F1 {summary['macro_f1']:.2f} | gap {summary['gap_train_test']:.2f} pp")
        return {"model": model, "history": hist, "summary": summary, "test_out": out,
                "per_class": per_class, "best_state_path": best_path}
