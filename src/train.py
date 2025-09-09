import argparse
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from .utils import load_config, seed_everything, ensure_dir
from .model import HQMLBOModel
from .metrics import metrics_for_logits
import os

import pandas as pd
from torch.utils.data import Dataset
from .preprocess import TextPreprocessor
from .features import HashVectorizer

import random, pandas as pd

def read_random_sample(csv_path, n, chunksize=5000):
    """Reservoir sampling to get n random rows without loading whole file."""
    it = pd.read_csv(csv_path, chunksize=chunksize)
    result = None; total = 0
    for chunk in it:
        if result is None:
            result = chunk.sample(min(len(chunk), n), random_state=1337)
            total = len(chunk)
        else:
            for _, row in chunk.iterrows():
                total += 1
                j = random.randint(1, total)
                if j <= n:
                    result.iloc[j-1] = row
    return result.reset_index(drop=True)

class ToyTextDataset(Dataset):
    def __init__(self, csv_path: str, hash_dim: int, preprocess_cfg: dict,
                 max_rows: int | None = None, seq_len: int = 8):
        if max_rows is not None:
            df = read_random_sample(csv_path, max_rows)
        else:
            df = pd.read_csv(csv_path)

        # normalize label column names/values
        if "label" not in df.columns and "sentiment" in df.columns:
            df = df.rename(columns={"sentiment": "label"})
        if df["label"].dtype == object:
            df["label"] = df["label"].str.lower().map({"positive": 1, "pos": 1,
                                                       "negative": 0, "neg": 0})

        self.texts = df["text"].astype(str).tolist()
        self.labels = torch.tensor(df["label"].astype(int).values, dtype=torch.long)

        self.preproc = TextPreprocessor(preprocess_cfg)
        self.hash = HashVectorizer(hash_dim)
        self.seq_len = int(seq_len)

        # preprocess once (tokens only)
        self.tokens = [self.preproc(t) for t in self.texts]

        # stratified 80/20 split
        y = self.labels.numpy()
        idx0 = np.where(y == 0)[0]; idx1 = np.where(y == 1)[0]
        rng = np.random.RandomState(1337); rng.shuffle(idx0); rng.shuffle(idx1)
        cut0 = max(1, int(0.8 * len(idx0))); cut1 = max(1, int(0.8 * len(idx1)))
        self.train_idx = np.concatenate([idx0[:cut0], idx1[:cut1]])
        self.val_idx   = np.concatenate([idx0[cut0:],  idx1[cut1:]])
        rng.shuffle(self.train_idx); rng.shuffle(self.val_idx)

    def __len__(self):
        return len(self.labels)

    # NEW: make this a real method (was wrongly nested in __init__)
    def _chunk_hash(self, v: np.ndarray) -> torch.Tensor:
        T = max(1, self.seq_len)
        D = int(v.shape[0])
        block = int(np.ceil(D / T))
        pad = T * block - D
        if pad > 0:
            v = np.pad(v, (0, pad), mode="constant")
        return torch.from_numpy(v.reshape(T, block).astype(np.float32))  # [T, block]

    def _vectorize_one(self, toks) -> torch.Tensor:
        v = np.zeros(self.hash.dim, dtype=np.float32)
        for tok in toks:
            j = self.hash._index(tok)
            v[j] += 1.0
        return self._chunk_hash(v)  # [T, D_per_step]

    def __getitem__(self, idx):
        return self._vectorize_one(self.tokens[idx]), self.labels[idx]

    def split_tensors(self):
        Xtr = torch.stack([self._vectorize_one(self.tokens[i]) for i in self.train_idx], dim=0)  # [Ntr, T, Din]
        ytr = self.labels[self.train_idx]
        Xval = torch.stack([self._vectorize_one(self.tokens[i]) for i in self.val_idx],   dim=0)  # [Nval, T, Din]
        yval = self.labels[self.val_idx]
        return Xtr, ytr, Xval, yval
    
class CyberDataset(Dataset):
    def __init__(self, csv_path: str, hash_dim: int, preprocess_cfg: dict,
                 max_rows: int | None = None, seq_len: int = 8):
        if max_rows is not None:
            df = read_random_sample(csv_path, max_rows)
        else:
            df = pd.read_csv(csv_path)

        self.texts = df["tweet_text"].astype(str).tolist()
        labcol = "cyberbullying_type"
        cats = df[labcol].astype(str).str.lower().str.strip().fillna("not_cyberbullying")
        y = (cats != "not_cyberbullying").astype(int).values
        self.labels = torch.tensor(y, dtype=torch.long)

        self.preproc = TextPreprocessor(preprocess_cfg)
        self.hash = HashVectorizer(hash_dim)
        self.seq_len = int(seq_len)
        self.tokens = [self.preproc(t) for t in self.texts]

        # stratified 80/20 split
        y = self.labels.numpy()
        classes = np.unique(y)
        idxs = [np.where(y == c)[0] for c in classes]
        rng = np.random.RandomState(1337)
        for arr in idxs: rng.shuffle(arr)
        cuts = [max(1, int(0.8 * len(arr))) for arr in idxs]
        self.train_idx = np.concatenate([arr[:cut] for arr, cut in zip(idxs, cuts)])
        self.val_idx   = np.concatenate([arr[cut:]  for arr, cut in zip(idxs, cuts)])
        rng.shuffle(self.train_idx); rng.shuffle(self.val_idx)

    def __len__(self):
        return len(self.labels)

    # NEW: real method (not nested)
    def _chunk_hash(self, v: np.ndarray) -> torch.Tensor:
        T = max(1, self.seq_len)
        D = int(v.shape[0])
        block = int(np.ceil(D / T))
        pad = T * block - D
        if pad > 0:
            v = np.pad(v, (0, pad), mode="constant")
        return torch.from_numpy(v.reshape(T, block).astype(np.float32))  # [T, block]

    def _vectorize_one(self, toks) -> torch.Tensor:
        v = np.zeros(self.hash.dim, dtype=np.float32)
        for tok in toks:
            j = self.hash._index(tok)
            v[j] += 1.0
        return self._chunk_hash(v)  # [T, D_per_step]

    def __getitem__(self, idx):
        return self._vectorize_one(self.tokens[idx]), self.labels[idx]

    def split_tensors(self):
        Xtr = torch.stack([self._vectorize_one(self.tokens[i]) for i in self.train_idx], dim=0)
        ytr = self.labels[self.train_idx]
        Xval = torch.stack([self._vectorize_one(self.tokens[i]) for i in self.val_idx], dim=0)
        yval = self.labels[self.val_idx]
        return Xtr, ytr, Xval, yval



def train_once(cfg: Dict) -> float:
    seed_everything(cfg.get("seed", 1337))
    ensure_dir(cfg.get("output_dir", "runs/exp001"))

    F_dim   = cfg["features"]["hash_vectorizer"]["dim"]  # hash space (full D)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs      = cfg["train"]["batch_size"]
    seq_len = int(cfg["data"].get("seq_len", 8))  # <- only if you applied the chunking patch

    # ---- Sentiment dataset ----
    sa_csv = cfg["data"]["sentiment_csv"]
    mr_sa  = cfg["data"].get("max_rows", {}).get("sentiment", None)
    sa_ds  = ToyTextDataset(
        sa_csv,
        hash_dim=F_dim,
        preprocess_cfg=cfg["preprocess"],
        max_rows=mr_sa,
        seq_len=seq_len,              # <- pass seq_len if patched
    )
    Xtr_s, ytr_s, Xval_s, yval_s = sa_ds.split_tensors()

    # ---- Cyber dataset ----
    cb_csv = cfg["data"]["cyber_csv"]
    mr_cb  = cfg["data"].get("max_rows", {}).get("cyber", None)
    cb_ds  = CyberDataset(
        cb_csv,
        hash_dim=F_dim,
        preprocess_cfg=cfg["preprocess"],
        max_rows=mr_cb,
        seq_len=seq_len,              # <- pass seq_len if patched
    )
    Xtr_c, ytr_c, Xval_c, yval_c = cb_ds.split_tensors()

    # --- per-time-step width must match across tasks ---
    per_step_dim_s = int(Xtr_s.size(-1))
    per_step_dim_c = int(Xtr_c.size(-1))
    assert per_step_dim_s == per_step_dim_c, (
        f"Per-step dims differ: SA={per_step_dim_s}, CB={per_step_dim_c}. "
        "Use the same seq_len and hash_dim for both datasets."
    )
    per_step_dim = per_step_dim_s

    # ---- Model (expects per-step width) ----
    tasks = cfg["model"]["tasks"]
    model = HQMLBOModel(
        input_dim=per_step_dim,
        hidden_size=cfg["model"]["hidden_size"],
        dropout=cfg["model"]["dropout"],
        quantum_cfg=cfg["quantum"],
        tasks=tasks,
    ).to(device)  # HQMLBOModel -> QLSTMClassifier shape contract stays the same. :contentReference[oaicite:2]{index=2}

    # ---- DataLoaders (build once) ----
    dl_sa = DataLoader(TensorDataset(Xtr_s, ytr_s), batch_size=bs, shuffle=True)
    dl_cb = DataLoader(TensorDataset(Xtr_c, ytr_c), batch_size=bs, shuffle=True)

    # ---- Sanity prints (optional) ----
    print("SA train label counts:", dict(zip(*np.unique(ytr_s.numpy(), return_counts=True))))
    print("CB train label counts:", dict(zip(*np.unique(ytr_c.numpy(), return_counts=True))))

    # ---- Losses ----
    counts = np.bincount(ytr_c.numpy())
    w = 1.0 / np.maximum(counts, 1); w = w * (len(counts) / w.sum())
    w_cb = torch.tensor(w, dtype=torch.float32, device=device)
    ce_sa = nn.CrossEntropyLoss()
    ce_cb = nn.CrossEntropyLoss(weight=w_cb)

    # ---- Optim & sched ----
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    # ---- Early-stop controls ----
    epochs   = cfg["train"]["epochs"]
    patience = int(cfg["train"].get("patience", 5))
    min_delta= float(cfg["train"].get("min_delta", 0.0))
    target   = cfg["train"].get("early_stop_target", "cyber_f1")

    best = -float("inf"); bad = 0; best_state = None

    # helper to cycle shorter loader
    def next_or_cycle(it, dl):
        try:
            return next(it), it
        except StopIteration:
            it = iter(dl); return next(it), it

    for epoch in range(epochs):
        model.train()
        it_sa = iter(dl_sa)
        it_cb = iter(dl_cb)

        sa_loss_sum = 0.0; sa_n = 0
        cb_loss_sum = 0.0; cb_n = 0

        steps = max(len(dl_sa), len(dl_cb))
        for step in range(steps):
            if step % 2 == 0:
                # ---- Sentiment step ----
                (Fb, y), it_sa = next_or_cycle(it_sa, dl_sa)
                Fb, y = Fb.float().to(device), y.long().to(device)

                sent_logits, cyber_logits = model(Fb)
                loss = ce_sa(sent_logits, y)

                opt.zero_grad()
                loss.backward()
                opt.step()

                sa_loss_sum += float(loss.item()); sa_n += 1

            else:
                # ---- Cyber step ----
                (Fb, y), it_cb = next_or_cycle(it_cb, dl_cb)
                Fb, y = Fb.float().to(device), y.long().to(device)

                sent_logits, cyber_logits = model(Fb)
                loss = ce_cb(cyber_logits, y)

                opt.zero_grad()
                loss.backward()
                opt.step()

                cb_loss_sum += float(loss.item()); cb_n += 1

        # quick train-loss view
        print(f"Train avg losses | SA={sa_loss_sum/max(1,sa_n):.4f} CB={cb_loss_sum/max(1,cb_n):.4f}")

        # ----- validation on both tasks -----
        model.eval()
        with torch.no_grad():
            # SA val
            s_logits, _ = model(Xval_s.float().to(device))
            s_np = s_logits.detach().cpu().numpy()
            ys_np = yval_s.detach().cpu().numpy()
            s_metrics = metrics_for_logits(s_np, ys_np)

            # CB val
            _, c_logits = model(Xval_c.float().to(device))
            c_np = c_logits.detach().cpu().numpy()
            yc_np = yval_c.detach().cpu().numpy()
            c_metrics = metrics_for_logits(c_np, yc_np)

        # choose early-stop signal
        if target == "sent_f1":
            signal = s_metrics["f1"]
        elif target == "avg":
            signal = 0.5 * (s_metrics["f1"] + c_metrics["f1"])
        else:
            signal = c_metrics["f1"]

        # step scheduler on the chosen signal
        sched.step(signal)

        improved = signal > (best + min_delta)
        if improved:
            best = signal
            bad = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping at epoch {epoch} (best {target}={best:.3f})")
                break

        print(f"Epoch {epoch:02d} | SA F1={s_metrics['f1']:.3f} Acc={s_metrics['acc']:.3f} "
              f"| CB F1={c_metrics['f1']:.3f} Acc={c_metrics['acc']:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return float(best)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    best = train_once(cfg)
    print({"best_macro_f1": best})

if __name__ == "__main__":
    main()