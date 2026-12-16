"""A zoo of CATE model variants of deliberately varied quality, for signal-agreement studies."""

from __future__ import annotations

from collections.abc import Callable

from counterfact.models import CATEEstimator, CFRNet, Dragonnet, MetaLearner, TARNet


def model_zoo(outcome: str = "binary") -> dict[str, Callable[[int], CATEEstimator]]:
    o = outcome
    return {
        "S-learner": lambda s: MetaLearner("s", seed=s),
        "T-learner": lambda s: MetaLearner("t", seed=s),
        "X-learner": lambda s: MetaLearner("x", seed=s),
        "T-learner(shallow)": lambda s: MetaLearner("t", seed=s, max_iter=10),
        "TARNet(1ep)": lambda s: TARNet(epochs=1, seed=s, outcome=o),
        "TARNet(small)": lambda s: TARNet(rep_width=32, head_width=16, seed=s, outcome=o),
        "TARNet": lambda s: TARNet(seed=s, outcome=o),
        "TARNet(nocal)": lambda s: TARNet(calibrate_heads=False, seed=s, outcome=o),
        "CFRNet(a=0.1)": lambda s: CFRNet(alpha=0.1, seed=s, outcome=o),
        "CFRNet(a=1)": lambda s: CFRNet(alpha=1.0, seed=s, outcome=o),
        "CFRNet(a=10)": lambda s: CFRNet(alpha=10.0, seed=s, outcome=o),
        "Dragonnet": lambda s: Dragonnet(seed=s, outcome=o),
    }
