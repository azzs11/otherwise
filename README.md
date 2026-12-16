# Otherwise

**Measuring what would have happened anyway.**

Most ML predicts what *will* happen. Otherwise estimates what happens *because of* an action: the
individual treatment effect (CATE) of an intervention. It uses neural treatment-effect models, then
decides who to act on. It runs on Criteo Uplift v2.1 (~14M real, randomised records).

The research question: how far can you trust a causal model on real data, where the counterfactual
is never observed? And do the standard uplift metrics (Qini / AUUC) stay honest when the data carries
structural bias?

## Status

- [x] **P0**: environment, data pipeline, meta-learner + TARNet baselines, first Qini / AUUC
- [ ] **P1**: full deep CATE system (TARNet / CFRNet / Dragonnet) + policy layer
- [ ] **P2**: correctness on known truth (semi-simulated PEHE, placebo control)
- [ ] **P3**: real-data validation signals + metric stability under injected bias
- [ ] **P4**: packaging, one-command reproduction

## Quickstart

```bash
uv sync
mkdir -p data/raw
curl -L -o data/raw/criteo-research-uplift-v2.1.csv.gz \
  https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
uv run python scripts/p0_baselines.py           # 200k-row subsample, ~1 min on a laptop
uv run pytest
```

Settings are read from `CF_*` environment variables (`CF_SAMPLE_SIZE`, `CF_OUTCOME`, `CF_SEED`, `CF_DEVICE`).

## Credits

Reused and cited, not claimed: TARNet / CFRNet (Shalit et al., 2017), Dragonnet (Shi et al., 2019),
S/T/X meta-learners (Künzel et al., 2019), Microsoft EconML, Criteo Uplift dataset (Diemert et al., 2018).
