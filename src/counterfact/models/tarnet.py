"""TARNet (Shalit, Johansson & Sontag, 2017): shared representation, one head per arm."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _mlp(d_in: int, width: int, depth: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(d_in if i == 0 else width, width), nn.ELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class _TARNetModule(nn.Module):
    def __init__(
        self, d_in: int, rep_width: int, rep_depth: int, head_width: int, head_depth: int, dropout: float
    ):
        super().__init__()
        self.phi = _mlp(d_in, rep_width, rep_depth, dropout)
        self.h0 = nn.Sequential(_mlp(rep_width, head_width, head_depth, dropout), nn.Linear(head_width, 1))
        self.h1 = nn.Sequential(_mlp(rep_width, head_width, head_depth, dropout), nn.Linear(head_width, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.phi(x)
        return self.h0(r).squeeze(-1), self.h1(r).squeeze(-1)


class TARNet:
    """TARNet trained on factual outcomes.

    ``outcome="binary"`` uses logits + BCE and reports CATE as a difference of
    probabilities; ``"continuous"`` uses MSE. Features are standardised on fit.
    """

    name = "TARNet"

    def __init__(
        self,
        outcome: str = "binary",
        rep_width: int = 128,
        rep_depth: int = 3,
        head_width: int = 64,
        head_depth: int = 2,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        epochs: int = 20,
        val_fraction: float = 0.1,
        patience: int = 4,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if outcome not in ("binary", "continuous"):
            raise ValueError("outcome must be 'binary' or 'continuous'")
        self.outcome = outcome
        self.arch = dict(
            rep_width=rep_width,
            rep_depth=rep_depth,
            head_width=head_width,
            head_depth=head_depth,
            dropout=dropout,
        )
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.epochs = batch_size, epochs
        self.val_fraction, self.patience = val_fraction, patience
        self.device, self.seed = torch.device(device), seed
        self.history: list[dict[str, float]] = []

    def _loss(self, x, t, y) -> torch.Tensor:
        o0, o1 = self.net(x)
        o = torch.where(t.bool(), o1, o0)
        if self.outcome == "binary":
            return nn.functional.binary_cross_entropy_with_logits(o, y)
        return nn.functional.mse_loss(o, y)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> TARNet:
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-6
        x = torch.as_tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
        tt = torch.as_tensor(t, dtype=torch.float32)
        yy = torch.as_tensor(y, dtype=torch.float32)

        perm = torch.randperm(len(x), generator=g)
        n_val = int(len(x) * self.val_fraction)
        val, tr = perm[:n_val], perm[n_val:]

        self.net = _TARNetModule(X.shape[1], **self.arch).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, bad = float("inf"), None, 0
        for epoch in range(self.epochs):
            self.net.train()
            order = tr[torch.randperm(len(tr), generator=g)]
            total = 0.0
            for i in range(0, len(order), self.batch_size):
                b = order[i : i + self.batch_size]
                loss = self._loss(x[b].to(self.device), tt[b].to(self.device), yy[b].to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            self.net.eval()
            with torch.no_grad():
                v = self._loss(
                    x[val].to(self.device), tt[val].to(self.device), yy[val].to(self.device)
                ).item()
            self.history.append({"epoch": epoch, "train": total / len(tr), "val": v})
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: p.detach().clone() for k, p in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_outcomes(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        x = torch.as_tensor((X - self.mu_) / self.sd_, dtype=torch.float32).to(self.device)
        o0, o1 = [], []
        for i in range(0, len(x), 65536):
            a, b = self.net(x[i : i + 65536])
            o0.append(a)
            o1.append(b)
        y0, y1 = torch.cat(o0), torch.cat(o1)
        if self.outcome == "binary":
            y0, y1 = torch.sigmoid(y0), torch.sigmoid(y1)
        return y0.cpu().numpy(), y1.cpu().numpy()

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        y0, y1 = self.predict_outcomes(X)
        return y1 - y0
