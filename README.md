# Otherwise

**Measuring what would have happened anyway.**

Most ML predicts what *will* happen. Otherwise estimates what happens *because of* an action: the
individual treatment effect (CATE) of showing someone an ad. It then decides who is worth treating.
It runs on [Criteo Uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift): about 14M
real users from a randomised trial.

The research question is how far you can trust a causal model on real data, where the counterfactual
is never observed. In particular: **which validation signal should you use to pick a model, and does
it survive the structural biases real logs carry?** The field's default answer is Qini / AUUC.

## Findings

1. **Qini and AUUC are weak model-selection signals; tau-risk is much better.** Across 12 model
   variants, 5 data-generating setups and 4 seeds with known truth (real Criteo covariates, simulated
   outcomes), Qini's ranking of models agrees with the true error ranking at Kendall τ = 0.34
   [95% CI 0.18, 0.48]. The tau-risk family (IPW, doubly-robust, R-loss) reaches τ ≈ 0.77
   [0.70, 0.83]. The gap holds in every setup, including a rare outcome (1% base rate) and a weak effect.
2. **Part of Qini's weakness is sample size.** Tau-risk on 30k users ranks models about as well as Qini
   on 300k (τ 0.45 vs 0.44).
3. **Which signal survives bias in the logs** (the models are trained on clean data; only the
   validation logs are corrupted, at four strengths):
   - *Observed selection* (treatment depends on features): plain IPW tau-risk drops to τ 0.37 at
     moderate strength; the versions with an estimated propensity hold at ~0.6. Qini falls to ~0.1.
   - *A confounder the other features partly recover*: the corrections help. At the strongest bias,
     R-loss keeps τ 0.49 vs 0.22 for plain IPW and 0.10 for Qini.
   - *A truly latent confounder* (independent of every feature): Qini falls to τ ≈ 0 [−0.19, 0.19],
     no better than chance. The tau-risk family degrades to ≈ 0.5 but still points the right way,
     and the corrections no longer help, as expected when nothing observed carries the confounder.
   - *Outcome-dependent missingness*: every signal degrades, and the corrections add nothing (the
     problem is in the outcomes, not the features), but tau-risk keeps its lead: τ 0.41 vs 0.02 for
     Qini at full strength.
   - *Spillover*: every signal converges to τ ≈ 0.15–0.2. Nothing in the logs can reveal it.
4. **Criteo Uplift is not a perfectly randomised trial, and it matters.** The 12 features predict
   treatment slightly better than chance (out-of-fold AUC 0.509, about 6 standard errors above 0.5;
   other analyses report the same, and attribute it to pooling tests with different treatment ratios).
   A control-only model predicts that treated users would have visited 0.0025 more often even without
   the ad. On 3M users the raw treated-minus-control difference is 0.0097 visits per user; the
   feature-adjusted (cross-fitted AIPW) estimate is 0.0070 ± 0.0005. The raw difference overstates the
   ad's effect by about 30%. Everything below uses estimates that adjust for this.
5. **On real data, adjusting for the imbalance shrinks the evidence for model differences.** On 300k
   held-out users, plain tau-risk (which assumes a perfect trial) separates 7 of 11 models from TARNet
   at 95% confidence; the doubly-robust tau-risk separates 3 (both T-learners worse, the S-learner
   slightly better). Qini separates 2.
6. **Deep CATE models recover planted effects and rank real users better than meta-learners.** On
   simulated outcomes, TARNet and Dragonnet reach rank correlation 0.98 with the true effect
   (T-learner 0.88), and a placebo treatment comes out at zero. On the realistic ad-like scenario the
   meta-learners do no better than predicting a constant, while the deep models cut that error by about
   40%. On real visits (1M rows, 5-member ensembles), TARNet reaches Qini 0.0036 vs 0.0020 for a
   T-learner, and the deep models' average effect (0.0072–0.0075) matches the adjusted estimate.
7. **The winner depends on the outcome.** On the rare *conversion* outcome (0.3% base rate, 3M rows),
   TARNet, a top model for visits, ranks last on Qini and is beaten by 3 variants on the doubly-robust
   tau-risk. A model chosen on one outcome should be re-validated on the next.
8. **Targeting pays once treatment has a cost.** With no cost, treating everyone is as good as any
   targeting policy. Once treating costs at least 0.5x the average effect, the TARNet policy beats the
   best blanket policy with a 95% interval above zero (+0.0057 visits per user at 1x the effect).

9. **Representation balancing is not what makes a model robust.** When the *training* data carries
   the bias (5 models, 5 seeds), CFRNet's MMD balancing does worst under observed selection: its
   error grows about 4x (PEHE 0.013 → 0.053 at the strongest bias), while TARNet and Dragonnet only
   about double (0.009 → 0.017–0.019). Under a strong hidden confounder, the simpler X-learner degrades
   least (0.025 vs 0.034–0.040 for the deep models). Strong outcome-dependent missingness defeats every
   model alike (PEHE ≈ 0.08).

Negative and mixed results are reported as they came, including two bugs in my own code. The deep
models' output heads are recalibrated after training. The first version calibrated on the heads'
own training rows; the second assumed perfect randomisation and pulled every effect up to the
inflated raw difference. The current version reweights an unseen validation split to each arm's
population; regression tests on synthetic selection and on held-out real data fail on both earlier
versions.

![Which signal survives bias](docs/figures/p3c_signal_robustness.png)
![Qini curves on real Criteo](docs/figures/p1_qini.png)
![Model error under bias in the training data](docs/figures/p3b_bias_stress.png)
![Targeting gain vs cost](docs/figures/p4_costs_visit.png)

## Relation to prior work

Choosing a CATE model without ground truth has been studied before. Schuler et al. (2018) and
Saito & Yasui (2020) compared selection criteria on simulated data and proposed the transformed-outcome
and counterfactual-cross-validation risks; Curth & van der Schaar (2023) and Mahajan et al. (ICLR 2024)
ran large benchmarks of these criteria, mostly on ACIC / IHDP-style semi-synthetic data, and found no
single winner. Nie & Wager (2021) introduced the R-loss.

What this project adds, as far as I know:

- **The industry default as the baseline.** Qini / AUUC are what uplift practitioners actually report,
  and they are rarely compared head to head with the risk-based criteria. Here they are, on a large
  real ad trial, with sample-size curves.
- **Bias in the validation logs, not just in the training data.** Each of four structural biases
  (observed selection, latent confounding, outcome-dependent missingness, spillover) is injected at a
  controlled strength into the logs used for validation, and every signal's agreement with the truth is
  measured as the bias grows. The result is a map of when each signal can be trusted.
- **A tool that applies the result.** `counterfact validate` uses the signals that held up, checks
  whether the data is really randomised, and says when it is not safe to pick a winner.

## Use it on your own model

Give it one column of predicted effects per model, plus the treatment and outcome columns:

```bash
counterfact validate preds.csv --treatment t --outcome y --propensity 0.85
counterfact validate preds.csv --treatment t --outcome y --features f0,f1,f2   # not sure it's an RCT
```

On the real Criteo predictions from this project (2.5 seconds):

```
Validated 3 model(s) on 300,000 rows (85.0% treated; outcome events: 12,600 treated, 1,701 control).
Primary signal: IPW tau-risk (lower is better).

model                        IPW tau-risk   diff vs best [95% CI]               Qini
tarnet                           0.308751   +0.00e+00 [+0.00e+00, +0.00e+00]   0.00350
dragonnet                        0.308999   +2.47e-04 [+4.66e-05, +4.72e-04]   0.00254  worse
t_learner                        0.309115   +3.64e-04 [+9.73e-05, +6.34e-04]   0.00233  worse

Recommendation: tarnet is significantly better than every other model.
```

With `--features`, it checks whether treatment can be predicted from the features. If it can, the
data is not a clean trial, and it switches to the doubly-robust tau-risk and warns about what that
cannot fix. From Python:

```python
from counterfact.report import validate_models

report = validate_models({"a": tau_a, "b": tau_b}, t, y, propensity=0.85)
print(report.to_text())
```

### Which metric to trust when

| Your situation | Use | Avoid |
|---|---|---|
| Randomised trial, known P(treat) | IPW tau-risk (with paired-bootstrap CIs) | Picking by Qini / AUUC alone |
| Treatment depends on features you have | DR tau-risk or IPW with an estimated propensity | Naive IPW with a constant P(treat) |
| Small test set (< ~100k) | Tau-risk; expect many ties | Any single-number winner without a CI |
| Confounders you can't observe | No signal is reliable; get a randomised holdout | Trusting any ranking |
| Outcomes missing depending on the outcome, or spillover | No signal is reliable; fix the logging | Trusting any ranking |
| Reporting results to stakeholders | Qini curve, as a picture of targeting value | Using it to choose the model |

## What's here

| Module | What it does |
|---|---|
| `counterfact.models` | TARNet, CFRNet (MMD balancing), Dragonnet (propensity head + targeted regularisation) with per-arm head recalibration; EconML S/T/X-learners; ensembles for uncertainty |
| `counterfact.validation` | Observable signals: IPW / DR tau-risk, R-loss, BLP test, GATES calibration, ensemble stability, paired bootstrap; cross-fitted nuisance models |
| `counterfact.report`, `counterfact.cli` | `counterfact validate`: model ranking with CIs, randomisation check and recommendation |
| `counterfact.policy` | Threshold, budget and conservative (lower-confidence-bound) treatment rules; IPW policy value net of cost |
| `counterfact.metrics` | Qini / uplift curves, AUUC, policy value, PEHE |
| `counterfact.bias` | Injects observed selection, hidden confounding, outcome-dependent missingness and spillover at a controlled strength |
| `counterfact.data` | Criteo loader (polars + parquet cache), semi-synthetic generator on real covariates |

## Reproduce

```bash
uv sync
make quick    # whole pipeline on small samples, a few minutes
make all      # every result and figure at full size (about a day on a 16 GB laptop CPU)
make test     # pyright + pytest with a 90% coverage floor
```

`make data` downloads the dataset (~311 MB) and verifies its SHA-256. Settings are read from `CF_*`
environment variables (`CF_SAMPLE_SIZE`, `CF_OUTCOME`, `CF_SEEDS`, `CF_DEVICE`, ...). Every result file
records the git commit, package versions and configuration it came from. CI runs the tests and the
quick pipeline from a cold clone on every push.

## Credits

Reused and cited, not claimed: TARNet / CFRNet (Shalit, Johansson & Sontag, 2017), Dragonnet (Shi, Blei
& Veitch, 2019), S/T/X meta-learners (Künzel et al., 2019), Microsoft EconML, the generic-ML BLP/GATES
tests (Chernozhukov et al., 2018), transformed-outcome risk (Athey & Imbens, 2016; Schuler et al., 2018),
counterfactual cross-validation (Saito & Yasui, 2020), the R-loss (Nie & Wager, 2021), model-selection
benchmarks (Curth & van der Schaar, 2023; Mahajan et al., 2024), deep ensembles (Lakshminarayanan et al.,
2017), and the Criteo Uplift dataset (Diemert et al., 2018). The open problems this project attempts are
stated in Panagopoulos et al. (2026, arXiv 2605.10430) and Yang et al. (2026, arXiv 2603.20775).

## License

Code: MIT (see `LICENSE`). The Criteo Uplift dataset is licensed separately under CC BY-NC-SA 4.0
(non-commercial). This repo does not redistribute it; `make data` downloads it from the source.
