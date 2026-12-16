# Otherwise

**Measuring what would have happened anyway.**

Most ML predicts what *will* happen. Otherwise estimates what happens *because of* an action: the
individual treatment effect (CATE) of showing someone an ad. It then decides who is worth treating.
It runs on [Criteo Uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift): about 14M
real users from a randomised trial.

The research question is how far you can trust a causal model on real data, where the counterfactual
is never observed, and whether the field's standard uplift metrics (Qini / AUUC) stay honest when the
data carries structural bias.

## Findings

1. **Deep CATE models rank users better than meta-learners on real data.** On 300k held-out users
   (1M-row sample, 5-member ensembles), TARNet reaches a Qini of 0.0035 against 0.0020 for a
   T-learner. CFRNet and Dragonnet land close to TARNet.
2. **They recover planted effects.** On real Criteo covariates with simulated outcomes, the deep
   models' rank correlation with the true effect is 0.94–0.98 (T-learner 0.88). A placebo treatment
   comes out at zero (every |z| ≤ 1.06 across seeds).
3. **Qini is a weak model-selection signal; tau-risk is much better.** Across a zoo of 12 model
   variants with known truth, Qini's model ranking agrees with the true error ranking at Kendall
   τ ≈ 0.19, and picking by Qini gives a model 75% worse than the best. The IPW tau-risk reaches
   τ ≈ 0.70 with 6.5% regret. Part of the gap is sample size: Qini needs ~10x the data to match tau-risk.
   On real Criteo, Qini can't separate 9 of 11 models from TARNet at 95% confidence; tau-risk separates 7.
4. **Under structural bias, Qini stops tracking the truth.** With selection bias, a hidden confounder,
   outcome-dependent missingness or spillover injected into the logs, Qini's agreement with the true
   model ranking falls from τ ≈ 0.5 on clean data to around zero or below at strong bias (mean −0.24 at
   the strongest hidden confounding; 5 seeds). At that point it is no better than picking a model at random.
   Outcome-dependent missingness also inflates Qini for every model.
5. **Targeting pays once treatment has a cost.** With no cost, treating everyone wins (the ad rarely
   hurts). Once treating costs at least ~0.005 visits per user, the TARNet policy beats the best blanket
   policy, with a 95% bootstrap interval above zero, peaking at about +0.009 visits per user (~19% of
   the base rate).

6. **Representation balancing is not what makes a model robust.** Under observed selection, CFRNet's
   (MMD-balanced) error grows about 4x (PEHE 0.013 → 0.054), while TARNet and Dragonnet only about double
   (0.009 → 0.018–0.019). With a hidden confounder, Dragonnet's propensity head helps up to strong bias.
   No model survives strong outcome-dependent missingness.

Negative and mixed results are reported as they came. For example, MMD balancing (CFRNet) gives no
advantage in a randomised trial, where there is no imbalance to fix, and on real data the uncalibrated
TARNet scores slightly better on tau-risk than the calibrated one, the opposite of the simulated result.

![Qini curves on real Criteo](docs/figures/p1_qini.png)
![Signal agreement with truth](docs/figures/p3a_signal_agreement.png)
![Bias stress](docs/figures/p3b_bias_stress.png)
![Targeting gain vs cost](docs/figures/p4_costs.png)

## What's here

| Module | What it does |
|---|---|
| `counterfact.models` | TARNet, CFRNet (MMD balancing), Dragonnet (propensity head + targeted regularisation) with per-arm head recalibration; EconML S/T/X-learners; ensembles for uncertainty |
| `counterfact.policy` | Threshold, budget and conservative (lower-confidence-bound) treatment rules; IPW policy value net of cost |
| `counterfact.metrics` | Qini / uplift curves, AUUC, policy value, PEHE |
| `counterfact.validation` | Observable signals: BLP test, GATES calibration, IPW tau-risk, ensemble stability, paired bootstrap |
| `counterfact.bias` | Injects observed selection, hidden confounding, outcome-dependent missingness and spillover at a controlled strength |
| `counterfact.data` | Criteo loader (polars + parquet cache), semi-synthetic generator on real covariates |

## Reproduce

```bash
uv sync
make quick    # whole pipeline on small samples, a few minutes
make all      # every result and figure at full size (several hours on a 16 GB laptop CPU)
make test
```

`make data` downloads the dataset (~311 MB) and verifies its SHA-256. Settings are read from `CF_*`
environment variables (`CF_SAMPLE_SIZE`, `CF_OUTCOME`, `CF_SEED`, `CF_DEVICE`). CI runs the tests and
the quick pipeline from a cold clone on every push.

## Credits

Reused and cited, not claimed: TARNet / CFRNet (Shalit, Johansson & Sontag, 2017), Dragonnet (Shi, Blei
& Veitch, 2019), S/T/X meta-learners (Künzel et al., 2019), Microsoft EconML, the generic-ML BLP/GATES
tests (Chernozhukov et al.), transformed-outcome risk (Athey & Imbens, 2016; Schuler et al., 2018), deep
ensembles (Lakshminarayanan et al., 2017), and the Criteo Uplift dataset (Diemert et al., 2018).
The open problems this project attempts are stated in Panagopoulos et al. (2026, arXiv 2605.10430) and
Yang et al. (2026, arXiv 2603.20775).

## License

Code: MIT (see `LICENSE`). The Criteo Uplift dataset is licensed separately under CC BY-NC-SA 4.0
(non-commercial). This repo does not redistribute it; `make data` downloads it from the source.
