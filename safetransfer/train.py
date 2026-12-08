"""Fine-tuning and prediction with a plain PyTorch loop.

A small loop instead of the Hugging Face Trainer keeps behaviour identical across the transformers
versions installed on Kaggle and Colab, and makes the few-shot schedule explicit.
"""
from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# short names used in configs; any other Hugging Face model id also works
MODELS = {
    "roberta": "FacebookAI/roberta-base",  # English only (translate-test)
    "xlmr": "FacebookAI/xlm-roberta-base",
    "mbert": "google-bert/bert-base-multilingual-cased",
    "arabert": "aubmindlab/bert-base-arabertv02-twitter",
    "marbert": "UBC-NLP/MARBERTv2",
    "camelbert": "CAMeL-Lab/bert-base-arabic-camelbert-da",
}

# With fp16, GradScaler skips the first optimiser step(s) while it finds a loss scale that does not overflow;
# the scheduler still steps, so PyTorch warns once per run. Harmless, and it floods the notebook log.
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`")


@dataclass
class TrainConfig:
    lr: float = 2e-5
    batch_size: int = 16
    eval_batch_size: int = 64
    max_len: int = 128
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    source_epochs: int = 2  # stage 1: training on a large source set (English or other dialects)
    min_steps: int = 200  # stage 2 (few-shot): at least this many optimiser steps ...
    min_epochs: int = 3  # ... and at least this many epochs ...
    max_epochs: int = 20  # ... but never more than this many
    fp16: bool = True
    pad_to_max: bool = False  # fixed-length batches: much faster on CPU (smoke tests); slower on GPU
    # Stage 1 counts as failed if its last-epoch mean loss is still at least this share of the label entropy
    # (the loss of always predicting the class prior). It is then retrained with a new seed, at most
    # source_restarts times. Training loss only: no dev or test data is looked at. See docs/protocol.md.
    failed_loss_ratio: float = 0.9
    source_restarts: int = 2

    def target_epochs(self, n: int) -> int:
        steps_per_epoch = math.ceil(n / self.batch_size)
        return int(min(max(math.ceil(self.min_steps / steps_per_epoch), self.min_epochs), self.max_epochs))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_entropy(labels) -> float:
    """Entropy (nats) of the label distribution: the cross-entropy of a model that only learnt the class prior."""
    p = float(np.mean(labels))
    return 0.0 if p in (0.0, 1.0) else float(-(p * math.log(p) + (1 - p) * math.log(1 - p)))


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(model_name: str, seed: int):
    name = MODELS.get(model_name, model_name)
    set_seed(seed)  # makes the classification-head initialisation reproducible
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    return tok, model.to(device())


def _encode(tok, texts: list[str], cfg: TrainConfig, dev):
    padding = "max_length" if cfg.pad_to_max else True
    return tok(texts, padding=padding, truncation=True, max_length=cfg.max_len, return_tensors="pt").to(dev)


def _batches(n: int, size: int, shuffle: bool, gen: torch.Generator | None = None):
    order = torch.randperm(n, generator=gen).tolist() if shuffle else list(range(n))
    for i in range(0, n, size):
        yield order[i : i + size]


def fine_tune(model, tok, texts: list[str], labels: list[int], epochs: int, cfg: TrainConfig, seed: int, log=print,
              log_epochs: bool = True) -> float:
    """Train in place. Returns the mean training loss of the last epoch."""
    dev = device()
    use_amp = cfg.fp16 and dev.type == "cuda"
    model.train()
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = AdamW(groups, lr=cfg.lr)
    total = epochs * math.ceil(len(texts) / cfg.batch_size)
    warmup = int(cfg.warmup_ratio * total)
    sched = LambdaLR(opt, lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)
    y_all = torch.tensor(labels, dtype=torch.long)
    step, mean_loss = 0, float("nan")
    n_batches = math.ceil(len(texts) / cfg.batch_size)
    for epoch in range(epochs):
        running = 0.0
        for idx in _batches(len(texts), cfg.batch_size, shuffle=True, gen=gen):
            enc = _encode(tok, [texts[i] for i in idx], cfg, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**enc, labels=y_all[idx].to(dev)).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            step += 1
        mean_loss = running / max(1, n_batches)
        if log_epochs:
            log(f"    epoch {epoch + 1}/{epochs}  steps {step}/{total}  mean loss {mean_loss:.4f}")
    model.eval()
    return mean_loss


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], cfg: TrainConfig) -> np.ndarray:
    """P(offensive) for each text."""
    dev = device()
    model.eval()
    out = []
    for idx in _batches(len(texts), cfg.eval_batch_size, shuffle=False):
        enc = _encode(tok, [texts[i] for i in idx], cfg, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=cfg.fp16 and dev.type == "cuda"):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])
