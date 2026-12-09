# common.py - Shared utilities: data loading, model, SGD training, macro-F1.
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

ACTS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # a small MLP is fast enough on CPU
DATA_DIR = "data"
B_MIN, B_MAX = 16, 1024


def _prep(X, y):
    X = X.astype(np.float32).reshape(len(X), -1)   # (N, 28, 28) -> (N, 784)
    if X.max() > 1:
        X /= 255.0                                  # make sure pixels are in [0, 1]
    return X, y.astype(np.int64)


def load_train_val(seed=0):
    """Load ONLY the training file and split it 80% train / 20% validation.
    stratify=y keeps the 10 class proportions identical in both splits."""
    X, y = _prep(np.load(f"{DATA_DIR}/train_X.npy"), np.load(f"{DATA_DIR}/train_y.npy"))
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    return Xtr, Xva, ytr, yva


def load_full_train():
    """Train + validation together (used for the final retraining after tuning)."""
    return _prep(np.load(f"{DATA_DIR}/train_X.npy"), np.load(f"{DATA_DIR}/train_y.npy"))


def load_test():
    """Call ONLY for the final evaluation. Never used during hyperparameter tuning."""
    return _prep(np.load(f"{DATA_DIR}/test_X.npy"), np.load(f"{DATA_DIR}/test_y.npy"))


def make_model(act, in_dim=784, hidden=128):
    """784 -> 128 -> 10 MLP; the hidden-layer activation is the tuned hyperparameter."""
    return nn.Sequential(nn.Linear(in_dim, hidden), ACTS[act](), nn.Linear(hidden, 10))


@torch.no_grad()
def macro_f1(model, X, y):
    model.eval()
    pred = model(torch.tensor(X, device=DEVICE)).argmax(1).cpu().numpy()
    return f1_score(y, pred, average="macro")


def train(B, act, Xtr, ytr, Xva=None, yva=None,
          max_epochs=150, lr=0.1, patience=10, seed=0):
    """Mini-batch SGD training.
    If validation data is given, "convergence" = early stopping: stop when the
    validation F1 has not improved for `patience` consecutive epochs.
    Returns the trained model and a history of per-epoch train/val F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    B = int(np.clip(round(B), B_MIN, B_MAX))       # guarantee a legal batch size
    model = make_model(act, in_dim=Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, device=DEVICE)
    yt = torch.tensor(ytr, device=DEVICE)

    hist = {"train_f1": [], "val_f1": []}
    best, bad = -1.0, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=DEVICE)   # reshuffle every epoch
        for i in range(0, len(Xt), B):                  # last batch may be smaller than B
            idx = perm[i:i + B]
            opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        hist["train_f1"].append(macro_f1(model, Xtr, ytr))
        if Xva is not None:
            v = macro_f1(model, Xva, yva)
            hist["val_f1"].append(v)
            if v > best + 1e-4:
                best, bad = v, 0
            else:
                bad += 1
                if bad >= patience:                     # converged
                    break
    return model, hist
