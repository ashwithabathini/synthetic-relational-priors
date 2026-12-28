# Synthetic Relational Priors: a tiny rebuild

Can a synthetic database generated from relational priors preserve enough
structure to train on? This is a small, honest version of the question behind
Capital One's NeurIPS 2026 workshop paper, "Synthetic Relational Priors (SRP)
for Generating Realistic Databases to Enhance Relational Foundation Model
Pretraining" by Kyaw Hponemyint, Pragya Srivastava, Alexandre Day, Pranab
Mohanty, and Giridharan Iyengar. Their work targets pretraining relational
foundation models; this rebuild tests the same core mechanism at analyst
scale: estimate priors, generate, validate.

## What I built

A three-table banking-style database (customers, accounts, transactions)
with primary-key/foreign-key structure, four customer segments, per-segment
cardinality (accounts per customer, transactions per account), lognormal
transaction amounts by segment and category, and a weekend spending pattern.
Priors are estimated from one half of a reference database. A fresh database
is then generated from those priors alone and checked against the held-out
half: foreign-key integrity, cardinality, amount distributions, feature
correlations, downstream churn-model utility (train on synthetic, test on
reference), and a nearest-neighbour privacy check.

## Results (5 seeds, synthetic reference)

| Check | Reference | Synthetic from priors |
|---|---|---|
| Foreign-key integrity | 100% | 100% |
| Accounts per customer | 2.42 | 2.43 |
| Transactions per account | 28.7 | 29.0 |
| Mean transaction amount | $190.2 | $190.4 |
| Median transaction amount | $76.4 | $77.7 |
| Churn rate | 11.2% | 14.2% |
| Feature correlation matrix, mean abs. difference | — | 0.027 |
| Churn AUC, train on reference | 0.795 | — |
| Churn AUC, train on synthetic | — | 0.789 |
| Nearest-neighbour distance to reference | 0.488 (ref to ref) | 0.495 (synth to ref) |

The headline: a churn model trained only on the synthetic database scored
AUC 0.789 on held-out reference customers, within 0.006 of the model trained
on reference data itself (0.795). Relational structure survived generation:
cardinality, amounts, and correlations all landed close, and synthetic rows
sit no closer to reference rows than reference rows sit to each other, which
is the basic privacy sanity check.

One honest miss: the synthetic churn rate ran high (14.2% vs 11.2%), because
the label rule was regenerated from segment rates plus behaviour terms
rather than copied. Ranking quality held up anyway, but calibrated
probabilities would need a correction step. That is exactly the kind of gap
that matters before synthetic data touches a real model.

## Honest limits

- The reference database is itself synthetic, generated in this repo with
  planted structure, because I have no real banking data. This tests whether
  prior-based generation preserves relational structure, not whether it
  matches any real bank.
- Priors here are simple parametric fits (Poisson cardinality, lognormal
  amounts). The original paper's priors are learned for foundation-model
  pretraining at far larger scale; nothing here reproduces their system or
  their results.
- The privacy check is a nearest-neighbour distance heuristic, not a formal
  privacy guarantee.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py   # writes results/summary.json
python -m pytest tests/ -q
```

## Credit

Original paper: Hponemyint et al., Capital One, NeurIPS 2026 workshop,
listed at https://www.capitalone.com/tech/ai/capital-one-research-accepted-at-neurips-2026/
This rebuild is independent work inspired by that paper; all numbers above
are from this repo's synthetic experiment.

Built by Ashwitha Bathini. Collaborator: Shajahan Mohammed — engineering
review and validation.
