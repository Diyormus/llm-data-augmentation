"""Train one model on one (augmented) dataset and evaluate it.

``train_and_eval(ds, spec, cfg, seed)`` is the single function every phase
calls. It
  1. applies the augmentation spec (offline: expand the training set once;
     online: transform each image every epoch),
  2. trains the model for the configured budget,
  3. picks the epoch with the best VALIDATION accuracy,
  4. evaluates that checkpoint on the test set,
and returns metrics plus validation diagnostics (per-class accuracy and the
confusion matrix) that Phase 4 can feed back to the LLM.

The test set is never used for any decision.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from augment import Augmenter


@dataclass
class TrainConfig:
    model: str
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float = 0.0
    device: str = "auto"
    eval_every: int = 1
    max_len: int = 64          # text only
    num_workers: int = 0       # image only
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- helpers
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def pick_device(name: str):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def metrics(y_true, y_pred, n_classes, loss=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    with np.errstate(invalid="ignore", divide="ignore"):
        per_class = np.where(cm.sum(1) > 0, cm.diagonal() / cm.sum(1), np.nan)
    return {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(n_classes)),
                                   zero_division=0)),
        "per_class_acc": [None if np.isnan(v) else round(float(v), 4) for v in per_class],
        "confusion": cm.tolist(),
        "loss": loss,
    }


def _summary(val, test, best_epoch, n_train_orig, n_train_aug, seconds, history):
    return {
        "val_acc": val["acc"], "val_f1": val["macro_f1"], "val_loss": val.get("loss"),
        "test_acc": test["acc"], "test_f1": test["macro_f1"],
        "best_epoch": best_epoch, "n_train_orig": n_train_orig, "n_train_aug": n_train_aug,
        "train_seconds": round(seconds, 2),
        "val_per_class_acc": val["per_class_acc"], "val_confusion": val["confusion"],
        "history": history,
    }


# ---------------------------------------------------------------- torch loop
def _torch_loop(model, train_loader, eval_fn, cfg, device, optimizer, scheduler, loss_fn):
    import torch

    best = ((-1.0, float("-inf")), None, 0)  # ((val_acc, -val_loss), state, epoch)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
            n += len(yb)
        if scheduler is not None:
            scheduler.step()
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            m = eval_fn("val")
            history.append({"epoch": epoch, "train_loss": round(total / max(n, 1), 4),
                            "val_acc": round(m["acc"], 4), "val_loss": round(m["loss"], 4)})
            score = (m["acc"], -m["loss"])  # ties on accuracy -> lower validation loss wins
            if score > best[0]:
                best = (score, copy.deepcopy(model.state_dict()), epoch)
    model.load_state_dict(best[1])
    return best[2], history


def _predict(model, loader, device):
    """Returns (predictions, mean cross-entropy loss)."""
    import torch
    import torch.nn.functional as F
    model.eval()
    preds, loss, n = [], 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            loss += F.cross_entropy(logits, yb.to(device), reduction="sum").item()
            n += len(yb)
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds), loss / max(n, 1)


# ---------------------------------------------------------------- time series
def train_timeseries(ds, spec, cfg: TrainConfig, seed: int):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from .networks import ResNet1D

    set_seed(seed)
    aug = Augmenter(spec, seed=seed)
    X_tr, y_tr = aug.expand(ds.X_train, ds.y_train)
    device = pick_device(cfg.device)

    def loader(X, y, shuffle):
        t = TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1),
                          torch.tensor(np.asarray(y), dtype=torch.long))
        return DataLoader(t, batch_size=cfg.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed))

    train_loader = loader(X_tr, y_tr, True)
    eval_loaders = {"val": loader(ds.X_val, ds.y_val, False), "test": loader(ds.X_test, ds.y_test, False)}
    y_eval = {"val": ds.y_val, "test": ds.y_test}

    model = ResNet1D(ds.n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    def eval_fn(split):
        pred, loss = _predict(model, eval_loaders[split], device)
        return metrics(y_eval[split], pred, ds.n_classes, loss)

    t0 = time.time()
    best_epoch, hist = _torch_loop(model, train_loader, eval_fn, cfg, device, opt, sched,
                                   torch.nn.CrossEntropyLoss())
    return _summary(eval_fn("val"), eval_fn("test"), best_epoch, len(ds.y_train), len(y_tr),
                    time.time() - t0, hist)


# ---------------------------------------------------------------- images
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


class ImageSet:
    """Map-style dataset for uint8 (N, H, W, 3) images.

    Defined at module level (not inside train_image) so DataLoader workers can
    pickle it: macOS starts workers with 'spawn', which pickles the dataset.
    ``aug`` is applied on the fly (online augmentation) when given.
    """

    def __init__(self, X, y, aug=None):
        self.X, self.y, self.aug = X, np.asarray(y), aug

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        import torch
        x = self.X[i]
        if self.aug is not None:
            x = self.aug(x)
        x = (x.astype(np.float32) / 255.0 - CIFAR_MEAN) / CIFAR_STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), int(self.y[i])


def seed_image_worker(worker_id):
    """Give every DataLoader worker its own reproducible augmentation stream.

    torch derives ``info.seed`` from the loader's seeded generator, so it is
    different per worker and per epoch, and identical across reruns.
    """
    import torch
    info = torch.utils.data.get_worker_info()
    aug = getattr(info.dataset, "aug", None)
    if aug is not None:
        aug.rng = np.random.default_rng(info.seed % (2**32))


def train_image(ds, spec, cfg: TrainConfig, seed: int):
    import torch
    from torch.utils.data import DataLoader
    from .networks import build_image_model

    set_seed(seed)
    aug = Augmenter(spec, seed=seed)
    X_tr, y_tr = aug.expand(ds.X_train, ds.y_train)  # no-op for online specs
    online = aug.spec.mode == "online" and not aug.is_empty
    device = pick_device(cfg.device)

    workers = cfg.num_workers
    train_loader = DataLoader(
        ImageSet(X_tr, y_tr, aug if online else None), batch_size=cfg.batch_size, shuffle=True,
        num_workers=workers, worker_init_fn=seed_image_worker if workers else None,
        persistent_workers=workers > 0, generator=torch.Generator().manual_seed(seed))
    # Evaluation only normalises, so the main process is fast enough (and avoids
    # starting new worker processes at every evaluation).
    eval_loaders = {s: DataLoader(ImageSet(X, y), batch_size=512, num_workers=0)
                    for s, X, y in [("val", ds.X_val, ds.y_val), ("test", ds.X_test, ds.y_test)]}
    y_eval = {"val": ds.y_val, "test": ds.y_test}

    model = build_image_model(cfg.model, ds.n_classes).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, nesterov=True,
                          weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    def eval_fn(split):
        pred, loss = _predict(model, eval_loaders[split], device)
        return metrics(y_eval[split], pred, ds.n_classes, loss)

    t0 = time.time()
    best_epoch, hist = _torch_loop(model, train_loader, eval_fn, cfg, device, opt, sched,
                                   torch.nn.CrossEntropyLoss())
    return _summary(eval_fn("val"), eval_fn("test"), best_epoch, len(ds.y_train), len(y_tr),
                    time.time() - t0, hist)


# ---------------------------------------------------------------- text
def train_text(ds, spec, cfg: TrainConfig, seed: int):
    set_seed(seed)
    aug = Augmenter(spec, seed=seed)
    X_tr, y_tr = aug.expand(ds.X_train, ds.y_train)
    t0 = time.time()
    if cfg.model == "tfidf":
        return _train_tfidf(ds, X_tr, y_tr, cfg, seed, t0)
    return _train_transformer(ds, X_tr, y_tr, cfg, seed, t0)


def _train_tfidf(ds, X_tr, y_tr, cfg, seed, t0):
    """Cheap CPU baseline: TF-IDF (word 1-2 grams) + logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=cfg.extra.get("C", 10.0), random_state=seed)
    clf.fit(vec.fit_transform(X_tr), y_tr)
    val = metrics(ds.y_val, clf.predict(vec.transform(ds.X_val)), ds.n_classes)
    test = metrics(ds.y_test, clf.predict(vec.transform(ds.X_test)), ds.n_classes)
    return _summary(val, test, 1, len(ds.y_train), len(y_tr), time.time() - t0, [])


def _train_transformer(ds, X_tr, y_tr, cfg, seed, t0):
    """Fine-tune a HuggingFace encoder (default ModernBERT-base, as in LMTransplant)."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = {"modernbert": "answerdotai/ModernBERT-base"}.get(cfg.model, cfg.model)
    device = pick_device(cfg.device)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=ds.n_classes, ignore_mismatched_sizes=True).to(device)

    def batches(X, y, shuffle):
        idx = list(range(len(y)))
        def collate(b):
            enc = tok([X[i] for i in b], padding=True, truncation=True, max_length=cfg.max_len,
                      return_tensors="pt")
            enc["labels"] = torch.tensor([int(y[i]) for i in b])
            return enc
        return DataLoader(idx, batch_size=cfg.batch_size if shuffle else 64, shuffle=shuffle,
                          collate_fn=collate, generator=torch.Generator().manual_seed(seed))

    def predict(X, y):
        model.eval()
        out = []
        with torch.no_grad():
            for b in batches(X, y, False):
                b = {k: v.to(device) for k, v in b.items() if k != "labels"}
                out.append(model(**b).logits.argmax(-1).cpu().numpy())
        return np.concatenate(out)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, history = (-1.0, None, 0), []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for b in batches(X_tr, y_tr, True):
            b = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            model(**b).loss.backward()
            opt.step()
        val_acc = metrics(ds.y_val, predict(ds.X_val, ds.y_val), ds.n_classes)["acc"]
        history.append({"epoch": epoch, "val_acc": round(val_acc, 4)})
        if val_acc > best[0]:
            best = (val_acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)
    model.load_state_dict(best[1])
    val = metrics(ds.y_val, predict(ds.X_val, ds.y_val), ds.n_classes)
    test = metrics(ds.y_test, predict(ds.X_test, ds.y_test), ds.n_classes)
    return _summary(val, test, best[2], len(ds.y_train), len(y_tr), time.time() - t0, history)


TRAINERS = {"timeseries": train_timeseries, "image": train_image, "text": train_text}


def train_and_eval(ds, spec, cfg: TrainConfig, seed: int = 0) -> dict:
    return TRAINERS[ds.modality](ds, spec, cfg, seed)
