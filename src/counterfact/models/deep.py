"""Neural CATE estimators sharing one training loop.

- TARNet (Shalit, Johansson & Sontag, 2017): shared representation, one outcome head per arm.
- CFRNet (same paper): TARNet + an integral-probability-metric penalty (MMD) that pulls the
  treated and control representation distributions together.
- Dragonnet (Shi, Blei & Veitch, 2019): TARNet + a propensity head on the representation and
  targeted regularisation.

Binary outcomes use logits + BCE and CATE = p1 - p0; continuous outcomes use MSE.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

_CHUNK = 65_536


def _mlp(d_in: int, width: int, depth: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(d_in if i == 0 else width, width), nn.ELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class _Net(nn.Module):
    def __init__(
        self, d_in, rep_width, rep_depth, head_width, head_depth, dropout, normalize_rep, propensity
    ):
        super().__init__()
        self.normalize_rep = normalize_rep
        self.phi = _mlp(d_in, rep_width, rep_depth, dropout)
        self.h0 = nn.Sequential(_mlp(rep_width, head_width, head_depth, dropout), nn.Linear(head_width, 1))
        self.h1 = nn.Sequential(_mlp(rep_width, head_width, head_depth, dropout), nn.Linear(head_width, 1))
        self.g = nn.Linear(rep_width, 1) if propensity else None
        self.eps = nn.Parameter(torch.zeros(1)) if propensity else None

    def forward(self, x):
        r = self.phi(x)
        if self.normalize_rep:
            r = r / (r.norm(dim=1, keepdim=True) + 1e-8)
        g = self.g(r).squeeze(-1) if self.g is not None else None
        return r, self.h0(r).squeeze(-1), self.h1(r).squeeze(-1), g


def mmd2_linear(r: torch.Tensor, t: torch.Tensor, p: float) -> torch.Tensor:
    """Linear-kernel MMD^2 between treated and control representations (CFR 'mmd2_lin')."""
    tb = t.bool()
    if tb.all() or not tb.any():
        return r.new_zeros(())
    diff = 2.0 * p * r[tb].mean(0) - 2.0 * (1.0 - p) * r[~tb].mean(0)
    return (diff**2).sum()


class _DeepCATE:
    name = "deep"
    _normalize_rep = False
    _propensity = False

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
        reweight: bool = False,
        calibrate_heads: bool = True,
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
        self.reweight, self.calibrate_heads = reweight, calibrate_heads
        self.history: list[dict[str, float]] = []

    # -- loss pieces ---------------------------------------------------------
    def _factual(self, o0, o1, t, y):
        """Factual loss; with ``reweight`` each arm contributes equally (CFR sample reweighting)."""
        o = torch.where(t.bool(), o1, o0)
        if self.outcome == "binary":
            per = nn.functional.binary_cross_entropy_with_logits(o, y, reduction="none")
        else:
            per = (o - y) ** 2
        if not self.reweight:
            return per.mean()
        w = t / (2 * self.p_) + (1 - t) / (2 * (1 - self.p_))
        return (w * per).mean()

    def _extra(self, r, o0, o1, g, t, y) -> torch.Tensor:
        return o0.new_zeros(())

    def _loss(self, x, t, y):
        r, o0, o1, g = self.net(x)
        return self._factual(o0, o1, t, y) + self._extra(r, o0, o1, g, t, y)

    # -- training ------------------------------------------------------------
    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray):
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-6
        self.p_ = float(np.mean(t))
        x = torch.as_tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
        tt = torch.as_tensor(t, dtype=torch.float32)
        yy = torch.as_tensor(y, dtype=torch.float32)

        perm = torch.randperm(len(x), generator=g)
        n_val = int(len(x) * self.val_fraction)
        val, tr = perm[:n_val], perm[n_val:]

        self.net = _Net(
            X.shape[1], **self.arch, normalize_rep=self._normalize_rep, propensity=self._propensity
        )
        self.net.to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        dev = self.device
        best, best_state, bad = float("inf"), None, 0
        self.history = []
        for epoch in range(self.epochs):
            self.net.train()
            order = tr[torch.randperm(len(tr), generator=g)]
            total = 0.0
            for i in range(0, len(order), self.batch_size):
                b = order[i : i + self.batch_size]
                loss = self._loss(x[b].to(dev), tt[b].to(dev), yy[b].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            self.net.eval()
            with torch.no_grad():
                # model selection on the factual loss only: the penalties are not comparable across epochs
                _, o0, o1, _ = self.net(x[val].to(dev))
                v = self._factual(o0, o1, tt[val].to(dev), yy[val].to(dev)).item()
            self.history.append({"epoch": epoch, "train": total / len(tr), "val_factual": v})
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: p.detach().clone() for k, p in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.offsets_ = (0.0, 0.0)
        if self.calibrate_heads:
            in_train = np.zeros(len(x), dtype=bool)
            in_train[tr.numpy()] = True
            self.offsets_ = self._fit_offsets(x, tt.numpy(), yy.numpy(), in_train)
        return self

    @torch.no_grad()
    def _fit_offsets(self, xv, tv, yv, in_train) -> tuple[float, float]:
        """Per-arm intercept shift (a one-parameter Platt-style recalibration per head).

        Head ``a`` is shifted so that its mean prediction over arm ``a``'s covariate distribution
        equals arm ``a``'s observed mean over ALL fitting data (every label: low noise). The mean
        prediction is taken over the validation split, which no part of the network trained on,
        with every unit weighted by its estimated probability of being in arm ``a`` (logistic
        propensity on the fitting data). That reweights the whole split to arm ``a``'s population.
        In a randomised trial the weights are almost constant, so this is the plain mean.

        Tempting versions that are biased or noisy:
        - the head's own training units: an overfit head sits too close to its own labels in
          sample (real Criteo: control head 0.0391 on its own units vs 0.0405 elsewhere), shrinking
          every deep model's effect estimate by ~18%;
        - all validation units, unweighted: right in an RCT, but under selection arm ``a``'s mean
          outcome is over a different population (synthetic selection test: ATE 0.21 vs 0.05 true);
        - only arm ``a``'s validation units: unbiased but noisy for a small arm (real Criteo control
          head off by 0.0011 from ~3k units);
        - the other arm's units: the shared representation trained on them through the other
          head's loss, so they are not unseen either.
        Falls back to the other arm's units (RCT only) when there is no validation split.
        """
        self.net.eval()
        outs = [self.net(xv[i : i + _CHUNK].to(self.device)) for i in range(0, len(xv), _CHUNK)]
        o0 = torch.cat([o[1] for o in outs])
        o1 = torch.cat([o[2] for o in outs])
        val = ~in_train
        e = None
        if val.any() and 0 < tv.sum() < len(tv):
            from sklearn.linear_model import LogisticRegression

            xn = xv.cpu().numpy()
            lr = LogisticRegression(max_iter=300).fit(xn, tv.astype(int))
            e = np.clip(lr.predict_proba(xn[val])[:, 1], 0.01, 0.99)
        offs = []
        for arm, o in ((0, o0), (1, o1)):
            arm_units = tv == arm
            if arm_units.sum() == 0:
                offs.append(0.0)
                continue
            if e is not None:
                unseen, w = val, (e if arm == 1 else 1 - e)
            else:
                unseen = ~arm_units
                w = np.ones(int(unseen.sum()))
            if unseen.sum() == 0:
                offs.append(0.0)
                continue
            w = w / w.sum()
            o = o.cpu().numpy()[unseen].astype(np.float64)
            target = float(yv[arm_units].mean())
            if self.outcome == "continuous":
                offs.append(target - float(w @ o))
                continue
            target = min(max(target, 1e-6), 1 - 1e-6)
            lo, hi = -10.0, 10.0
            for _ in range(60):  # bisection: weighted mean of sigmoid(o + b) is increasing in b
                mid = (lo + hi) / 2
                if w @ (1 / (1 + np.exp(-(o + mid)))) < target:
                    lo = mid
                else:
                    hi = mid
            offs.append((lo + hi) / 2)
        return offs[0], offs[1]

    # -- prediction ----------------------------------------------------------
    @torch.no_grad()
    def _forward_all(self, X: np.ndarray):
        self.net.eval()
        x = torch.as_tensor((X - self.mu_) / self.sd_, dtype=torch.float32)
        outs = [self.net(x[i : i + _CHUNK].to(self.device)) for i in range(0, len(x), _CHUNK)]
        o0 = torch.cat([o[1] for o in outs])
        o1 = torch.cat([o[2] for o in outs])
        g = torch.cat([o[3] for o in outs]) if outs[0][3] is not None else None
        return o0, o1, g

    def predict_outcomes(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        o0, o1, _ = self._forward_all(X)
        o0, o1 = o0 + self.offsets_[0], o1 + self.offsets_[1]
        if self.outcome == "binary":
            o0, o1 = torch.sigmoid(o0), torch.sigmoid(o1)
        return o0.cpu().numpy(), o1.cpu().numpy()

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        y0, y1 = self.predict_outcomes(X)
        return y1 - y0


class TARNet(_DeepCATE):
    name = "TARNet"


class CFRNet(_DeepCATE):
    """TARNet + alpha * MMD^2 between arm representations (normalised representation)."""

    name = "CFRNet"
    _normalize_rep = True

    def __init__(self, alpha: float = 1.0, **kw) -> None:
        super().__init__(**kw)
        self.alpha = alpha

    def _extra(self, r, o0, o1, g, t, y):
        return self.alpha * mmd2_linear(r, t, self.p_)


class Dragonnet(_DeepCATE):
    """TARNet + propensity head (weight ``alpha``) + targeted regularisation (weight ``beta``)."""

    name = "Dragonnet"
    _propensity = True

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, **kw) -> None:
        super().__init__(**kw)
        self.alpha, self.beta = alpha, beta

    def _extra(self, r, o0, o1, g, t, y):
        prop = nn.functional.binary_cross_entropy_with_logits(g, t)
        e = torch.sigmoid(g).clamp(0.01, 0.99)
        if self.outcome == "binary":
            q0, q1 = torch.sigmoid(o0), torch.sigmoid(o1)
        else:
            q0, q1 = o0, o1
        q = torch.where(t.bool(), q1, q0)
        h = t / e - (1 - t) / (1 - e)
        targeted = ((y - (q + self.net.eps * h)) ** 2).mean()
        return self.alpha * prop + self.beta * targeted

    def predict_propensity(self, X: np.ndarray) -> np.ndarray:
        _, _, g = self._forward_all(X)
        assert g is not None, "Dragonnet always has a propensity head"
        return torch.sigmoid(g).cpu().numpy()
