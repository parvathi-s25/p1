"""Tabular ResNet (PyTorch) for 4-class risk-tier classification."""

import numpy as np
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """x -> BatchNorm -> Linear -> ReLU -> Dropout -> Linear, then added back to x (skip connection)."""

    def __init__(self, width, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.body(x)


class TabularResNet(nn.Module):
    """Input layer -> N residual blocks -> BatchNorm/ReLU -> linear head (4 logits).

    forward() returns logits for training with CrossEntropyLoss; predict_proba() applies the softmax.
    """

    def __init__(self, n_features, n_classes=4, width=128, n_blocks=4, dropout=0.15):
        super().__init__()
        self.config = dict(n_features=n_features, n_classes=n_classes, width=width,
                           n_blocks=n_blocks, dropout=dropout)
        self.input = nn.Linear(n_features, width)
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, n_classes))

    def forward(self, x):
        return self.head(self.blocks(self.input(x)))


class SoftmaxWrapper(nn.Module):
    """Model whose output is the softmax probability of each tier (used by SHAP)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net(x), dim=1)


class Standardizer:
    """Per-column z-scoring fitted on training data; stored inside the model checkpoint."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


def train_resnet(X_train, y_train, X_val=None, y_val=None, epochs=120, batch_size=128,
                 lr=1e-3, weight_decay=1e-4, seed=0, patience=20, **arch):
    """Train on standardised inputs. If a validation set is given, keep the weights with the best
    validation loss (early stopping). Returns (net, standardizer, history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = Standardizer().fit(X_train)
    Xt = torch.from_numpy(scaler.transform(X_train))
    yt = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
    net = TabularResNet(X_train.shape[1], **arch)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)

    if X_val is not None:
        Xv = torch.from_numpy(scaler.transform(X_val))
        yv = torch.from_numpy(np.asarray(y_val, dtype=np.int64))
    best_loss, best_state, bad_epochs, history = float("inf"), None, 0, []

    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:  # BatchNorm needs at least 2 rows
                continue
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()

        if X_val is not None:
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(Xv), yv).item()
            history.append(val_loss)
            if val_loss < best_loss - 1e-4:
                best_loss, bad_epochs = val_loss, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, scaler, history


def resnet_predict_proba(net, scaler, X):
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(scaler.transform(X))), dim=1).numpy()
