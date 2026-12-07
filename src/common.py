"""Shared code for Assignment 4: data (digits only), the network, training, macro-F1.

The black-box function used by both tuners is `fitness(B, act)` = validation macro-F1 at convergence.
"""
import os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.environ.get("A4_DATA", os.path.join(ROOT, "data", "Assignment3-data"))
ACTS = ["relu", "sigmoid", "tanh"]
B_MIN, B_MAX = 16, 1024

# fixed training recipe (only B and the activation are tuned)
HIDDEN = 64
LR = 0.1
MAX_EPOCHS = 40
PATIENCE = 4          # "converged" = validation F1 did not improve for PATIENCE epochs
MIN_DELTA = 1e-4


def macro_f1(y_true, y_pred, n_classes=10):
    """Macro-averaged F1, written by hand. A class with no true and no predicted samples gets F1 = 0 (same as sklearn zero_division=0)."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def _flat(img):
    # images are dark ink on white; flip so ink = 1, then flatten to 784 numbers
    return (1.0 - np.asarray(img, dtype=np.float32).reshape(len(img), -1))


def load_digits(data_dir=DATA_DIR):
    """Pool all clients, keep digit classes (labels 0-9) only. Returns train X,y and test X,y."""
    tr = np.load(os.path.join(data_dir, "train_data.npy"), allow_pickle=True)
    te = np.load(os.path.join(data_dir, "test_data.npy"), allow_pickle=True)
    X = np.concatenate([np.asarray(c["images"]) for c in tr]); y = np.concatenate([np.asarray(c["labels"]) for c in tr])
    Xt = np.asarray(te[0]["images"]); yt = np.asarray(te[0]["labels"])
    m, mt = y < 10, yt < 10
    return _flat(X[m]), y[m].astype(np.int64), _flat(Xt[mt]), yt[mt].astype(np.int64)


def split_80_20(X, y, seed=0):
    """Random 80/20 split of the training data (fixed seed). Returns index arrays."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(y)); k = int(round(0.8 * len(y)))
    return p[:k], p[k:]


class Data:
    """Holds train / validation / test. The test arrays are only touched by `final_train`."""
    def __init__(self, data_dir=DATA_DIR, split_seed=0):
        X, y, self.Xte, self.yte = load_digits(data_dir)
        self.Xall, self.yall = X, y
        tri, vai = split_80_20(X, y, split_seed)
        self.tri, self.vai = tri, vai
        self.Xtr, self.ytr, self.Xva, self.yva = X[tri], y[tri], X[vai], y[vai]


def make_net(act, seed):
    torch.manual_seed(seed)
    a = {"relu": torch.nn.ReLU, "sigmoid": torch.nn.Sigmoid, "tanh": torch.nn.Tanh}[act]()
    return torch.nn.Sequential(torch.nn.Linear(784, HIDDEN), a, torch.nn.Linear(HIDDEN, 10))


def predict(net, X):
    with torch.no_grad():
        return net(torch.as_tensor(X)).argmax(1).numpy()


def train(Xtr, ytr, B, act, seed=0, Xva=None, yva=None, max_epochs=MAX_EPOCHS, patience=PATIENCE, lr=LR, fixed_epochs=None):
    """Mini-batch SGD (no momentum). With a validation set: stop when val F1 has not improved for `patience` epochs and
    keep the best epoch. Without one (final training): run `fixed_epochs` epochs.
    Returns dict(net, train_f1 per epoch, val_f1 per epoch, best_val_f1, best_epoch, epochs_run)."""
    B = int(B)
    if not (1 <= B):
        raise ValueError("batch size must be >= 1")
    torch.set_num_threads(1)
    net = make_net(act, seed)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    Xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr)
    g = torch.Generator().manual_seed(seed)
    n = len(ytr)
    tr_f1, va_f1 = [], []
    best, best_ep, best_state, bad = -1.0, 0, None, 0
    n_ep = fixed_epochs if fixed_epochs is not None else max_epochs
    for ep in range(1, n_ep + 1):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, B):                      # last batch may be smaller than B (kept, not dropped)
            idx = perm[i:i + B]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx]).backward()
            opt.step()
        tr_f1.append(macro_f1(ytr, predict(net, Xtr)))
        if Xva is not None:
            f = macro_f1(yva, predict(net, Xva)); va_f1.append(f)
            if f > best + MIN_DELTA:
                best, best_ep, bad = f, ep, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return dict(net=net, train_f1=tr_f1, val_f1=va_f1, best_val_f1=best, best_epoch=best_ep, epochs_run=len(tr_f1))


_DATA = None
def get_data():
    global _DATA
    if _DATA is None:
        _DATA = Data()
    return _DATA


def fitness(B, act, seed=0):
    """THE black-box function: validation macro-F1 at convergence for batch size B and activation `act`."""
    d = get_data()
    return train(d.Xtr, d.ytr, B, act, seed, d.Xva, d.yva)["best_val_f1"]


def final_train(B, act, seed=0, epochs=None):
    """Train on train+validation with the chosen hyperparameters, evaluate once on the test set.
    The number of epochs is the best epoch found on validation (or `epochs`)."""
    d = get_data()
    if epochs is None:
        epochs = train(d.Xtr, d.ytr, B, act, seed, d.Xva, d.yva)["best_epoch"]
    r = train(d.Xall, d.yall, B, act, seed, fixed_epochs=epochs)
    test_f1 = macro_f1(d.yte, predict(r["net"], d.Xte))
    return dict(train_f1=r["train_f1"], epochs=epochs, test_f1=test_f1)
