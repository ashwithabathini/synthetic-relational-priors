"""Tiny rebuild: synthetic relational databases from relational priors.

Inspired by Capital One's NeurIPS 2026 workshop paper "Synthetic Relational
Priors (SRP) for Generating Realistic Databases to Enhance Relational
Foundation Model Pretraining" (Hponemyint et al.). We generate a synthetic
customers/accounts/transactions database from priors estimated on a reference
split (segment mix, cardinality/degree distributions, amount distributions,
temporal patterns), then validate realism, downstream utility, and privacy
against a held-out reference split.

Honest limits: the "reference" database is itself synthetic, generated here
with planted structure, because we have no real banking data. The question
being tested is whether prior-based generation preserves relational
structure well enough for downstream modelling, not whether it matches any
real bank. No real records are used anywhere.
"""
import numpy as np

SEGMENTS = ["mass", "affluent", "student", "small_business"]
SEG_P = np.array([0.55, 0.20, 0.15, 0.10])
# Per-segment generating parameters for the reference database.
SEG_PARAMS = {
    # accounts lambda, txn/account lambda, amount log-mean, amount log-sd,
    # income log-mean ($k), churn base logit
    "mass":           dict(acct=1.1, txn=22, amt_mu=3.6, amt_sd=0.9,
                           inc_mu=4.1, churn=-0.7),
    "affluent":       dict(acct=2.2, txn=30, amt_mu=4.6, amt_sd=1.0,
                           inc_mu=5.1, churn=-1.4),
    "student":        dict(acct=0.7, txn=16, amt_mu=3.0, amt_sd=0.8,
                           inc_mu=3.2, churn=-0.1),
    "small_business": dict(acct=2.8, txn=55, amt_mu=5.0, amt_sd=1.1,
                           inc_mu=4.8, churn=-1.0),
}
CATEGORIES = ["groceries", "dining", "travel", "utilities", "retail",
              "transfer"]
CAT_P = np.array([0.28, 0.18, 0.08, 0.14, 0.20, 0.12])
CAT_AMT_SHIFT = np.array([-0.2, -0.5, 1.1, -0.1, 0.3, 0.8])


def generate_reference(n_customers, rng):
    """Plant a relational database with known structure."""
    seg_idx = rng.choice(len(SEGMENTS), size=n_customers, p=SEG_P)
    customers, accounts, txns = [], [], []
    acct_id = 0
    for cid in range(n_customers):
        seg = SEGMENTS[seg_idx[cid]]
        prm = SEG_PARAMS[seg]
        income = float(rng.lognormal(prm["inc_mu"], 0.45))
        tenure = float(rng.gamma(2.0, 2.2))
        n_acct = 1 + rng.poisson(prm["acct"])
        cust_txn_total, cust_txn_count = 0.0, 0
        for _ in range(n_acct):
            balance = float(rng.lognormal(8.0 + 0.35 * (prm["inc_mu"] - 4),
                                          1.0))
            accounts.append((acct_id, cid, balance))
            n_txn = rng.poisson(prm["txn"])
            cats = rng.choice(len(CATEGORIES), size=n_txn, p=CAT_P)
            amounts = rng.lognormal(prm["amt_mu"] + CAT_AMT_SHIFT[cats],
                                    prm["amt_sd"])
            # Temporal pattern: weekend uplift on dining/retail.
            days = rng.integers(0, 90, n_txn)
            weekend = (days % 7 >= 5)
            amounts = amounts * np.where(
                weekend & np.isin(cats, [1, 4]), 1.35, 1.0)
            for d, c, a in zip(days, cats, amounts):
                txns.append((acct_id, int(d), int(c), float(a)))
            cust_txn_total += float(amounts.sum())
            cust_txn_count += int(n_txn)
            acct_id += 1
        # Churn label depends on behaviour, so downstream utility is real.
        logit = (prm["churn"] - 0.22 * tenure - 0.35 * n_acct
                 - 0.004 * cust_txn_count
                 + 0.9 * (cust_txn_total < 1500))
        churn = int(rng.random() < 1 / (1 + np.exp(-logit)))
        customers.append((cid, int(seg_idx[cid]), income, tenure, churn))
    return {"customers": customers, "accounts": accounts, "txns": txns}


def estimate_priors(db):
    """Estimate relational priors from a reference database: segment mix,
    per-segment cardinality and amount distributions, category mix."""
    cust = db["customers"]
    acct = db["accounts"]
    txns = db["txns"]
    seg_of = {c[0]: c[1] for c in cust}
    priors = {"seg_p": np.zeros(len(SEGMENTS)), "seg": {}}
    for c in cust:
        priors["seg_p"][c[1]] += 1
    priors["seg_p"] /= len(cust)
    acct_per_cust = {}
    for _, cid, _ in acct:
        acct_per_cust[cid] = acct_per_cust.get(cid, 0) + 1
    txn_per_acct = {}
    for aid, _, _, _ in txns:
        txn_per_acct[aid] = txn_per_acct.get(aid, 0) + 1
    acct_seg = {a[0]: seg_of[a[1]] for a in acct}
    for s in range(len(SEGMENTS)):
        cust_s = [c for c in cust if c[1] == s]
        acct_counts = np.array([acct_per_cust[c[0]] for c in cust_s],
                               dtype=float)
        txn_counts = np.array([txn_per_acct.get(a[0], 0) for a in acct
                               if acct_seg[a[0]] == s], dtype=float)
        amounts = np.array([t[3] for t in txns if acct_seg[t[0]] == s])
        incomes = np.array([c[2] for c in cust_s])
        tenures = np.array([c[3] for c in cust_s])
        churns = np.array([c[4] for c in cust_s], dtype=float)
        priors["seg"][s] = dict(
            acct_lambda=max(acct_counts.mean() - 1, 0.05),
            txn_lambda=max(txn_counts.mean(), 1.0),
            amt_mu=float(np.log(amounts).mean()),
            amt_sd=float(np.log(amounts).std()),
            inc_mu=float(np.log(incomes).mean()),
            inc_sd=float(np.log(incomes).std()),
            tenure_shape=float(tenures.mean() ** 2 / tenures.var()),
            tenure_scale=float(tenures.var() / tenures.mean()),
            churn_rate=float(churns.mean()),
        )
    cats = np.array([t[2] for t in txns])
    priors["cat_p"] = np.bincount(cats, minlength=len(CATEGORIES)) / len(cats)
    return priors


def generate_from_priors(priors, n_customers, rng):
    """Generate a fresh database from estimated priors only. Churn is
    regenerated from a behaviour-linked rule fitted to segment churn rates,
    so the label relationship must be relearned downstream."""
    seg_idx = rng.choice(len(SEGMENTS), size=n_customers, p=priors["seg_p"])
    customers, accounts, txns = [], [], []
    acct_id = 0
    for cid in range(n_customers):
        s = int(seg_idx[cid])
        prm = priors["seg"][s]
        income = float(rng.lognormal(prm["inc_mu"], prm["inc_sd"]))
        tenure = float(rng.gamma(prm["tenure_shape"], prm["tenure_scale"]))
        n_acct = 1 + rng.poisson(prm["acct_lambda"])
        cust_txn_total, cust_txn_count = 0.0, 0
        for _ in range(n_acct):
            balance = float(rng.lognormal(8.0, 1.0))
            accounts.append((acct_id, cid, balance))
            n_txn = rng.poisson(prm["txn_lambda"])
            cats = rng.choice(len(CATEGORIES), size=n_txn, p=priors["cat_p"])
            amounts = rng.lognormal(prm["amt_mu"], prm["amt_sd"], n_txn)
            days = rng.integers(0, 90, n_txn)
            for d, c, a in zip(days, cats, amounts):
                txns.append((acct_id, int(d), int(c), float(a)))
            cust_txn_total += float(amounts.sum())
            cust_txn_count += int(n_txn)
            acct_id += 1
        base = np.log(prm["churn_rate"] / (1 - prm["churn_rate"]))
        logit = (base - 0.18 * (tenure - 4) - 0.3 * (n_acct - 2)
                 - 0.003 * (cust_txn_count - 40)
                 + 0.8 * (cust_txn_total < 1500))
        churn = int(rng.random() < 1 / (1 + np.exp(-logit)))
        customers.append((cid, s, income, tenure, churn))
    return {"customers": customers, "accounts": accounts, "txns": txns}


def customer_features(db):
    """Aggregate each customer to modelling features via the relations."""
    acct_cust = {a[0]: a[1] for a in db["accounts"]}
    agg = {}
    for c in db["customers"]:
        agg[c[0]] = dict(seg=c[1], income=c[2], tenure=c[3], churn=c[4],
                         n_acct=0, balance=0.0, n_txn=0, txn_total=0.0,
                         max_txn=0.0)
    for aid, cid, bal in db["accounts"]:
        agg[cid]["n_acct"] += 1
        agg[cid]["balance"] += bal
    for aid, _, _, amt in db["txns"]:
        a = agg[acct_cust[aid]]
        a["n_txn"] += 1
        a["txn_total"] += amt
        a["max_txn"] = max(a["max_txn"], amt)
    rows, y = [], []
    for cid in sorted(agg):
        a = agg[cid]
        rows.append([a["seg"], np.log(a["income"]), a["tenure"],
                     a["n_acct"], np.log1p(a["balance"]), a["n_txn"],
                     np.log1p(a["txn_total"]), np.log1p(a["max_txn"])])
        y.append(a["churn"])
    return np.array(rows, dtype=float), np.array(y)


def fk_integrity(db):
    cust_ids = {c[0] for c in db["customers"]}
    acct_ids = {a[0] for a in db["accounts"]}
    ok_acct = np.mean([a[1] in cust_ids for a in db["accounts"]])
    ok_txn = np.mean([t[0] in acct_ids for t in db["txns"]])
    return float(ok_acct), float(ok_txn)


def fit_logistic(X, y, epochs=400, lr=0.15):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        g = p - y
        w -= lr * (Xs.T @ g) / len(y)
        b -= lr * g.mean()
    return w, b, mu, sd


def predict_logistic(model, X):
    w, b, mu, sd = model
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def auc(y, score):
    order = np.argsort(score)
    ranks = np.empty(len(y), dtype=float)
    ranks[order] = np.arange(1, len(y) + 1)
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def nn_distance(A, B, sample=600, rng=None):
    """Mean distance from each sampled row in A to its nearest row in B
    (standardised space). Privacy check: synthetic rows should not sit
    closer to reference rows than reference rows sit to each other."""
    rng = rng or np.random.default_rng(0)
    mu, sd = B.mean(0), B.std(0) + 1e-9
    As, Bs = (A - mu) / sd, (B - mu) / sd
    idx = rng.choice(len(As), size=min(sample, len(As)), replace=False)
    dists = []
    for i in idx:
        d = np.sqrt(((Bs - As[i]) ** 2).sum(1))
        d = d[d > 1e-9]
        dists.append(d.min())
    return float(np.mean(dists))


def run_seed(seed):
    rng = np.random.default_rng(seed)
    reference = generate_reference(6000, rng)
    # Split customers: priors from first half, validate on second half.
    half = 3000
    train_ids = set(range(half))
    train_acct_ids = {a[0] for a in reference["accounts"]
                      if a[1] in train_ids}
    train_db = {
        "customers": [c for c in reference["customers"] if c[0] in train_ids],
        "accounts": [a for a in reference["accounts"] if a[1] in train_ids],
        "txns": [t for t in reference["txns"] if t[0] in train_acct_ids],
    }
    priors = estimate_priors(train_db)
    synth = generate_from_priors(priors, 3000, rng)

    X_ref, y_ref = customer_features(reference)
    X_tr, y_tr = X_ref[:half], y_ref[:half]
    X_te, y_te = X_ref[half:], y_ref[half:]
    X_syn, y_syn = customer_features(synth)

    model_ref = fit_logistic(X_tr, y_tr)
    model_syn = fit_logistic(X_syn, y_syn)
    amounts_ref = np.array([t[3] for t in reference["txns"]])
    amounts_syn = np.array([t[3] for t in synth["txns"]])
    acct_per_ref = len(reference["accounts"]) / len(reference["customers"])
    acct_per_syn = len(synth["accounts"]) / len(synth["customers"])
    txn_per_ref = len(reference["txns"]) / len(reference["accounts"])
    txn_per_syn = len(synth["txns"]) / len(synth["accounts"])
    corr_ref = np.corrcoef(X_te.T)
    corr_syn = np.corrcoef(X_syn.T)
    return {
        "fk_integrity_synth": fk_integrity(synth),
        "accounts_per_customer": (acct_per_ref, acct_per_syn),
        "txns_per_account": (txn_per_ref, txn_per_syn),
        "amount_mean": (float(amounts_ref.mean()),
                        float(amounts_syn.mean())),
        "amount_median": (float(np.median(amounts_ref)),
                          float(np.median(amounts_syn))),
        "corr_matrix_mean_abs_diff": float(
            np.abs(corr_ref - corr_syn).mean()),
        "auc_train_reference": auc(y_te, predict_logistic(model_ref, X_te)),
        "auc_train_synthetic": auc(y_te, predict_logistic(model_syn, X_te)),
        "nn_dist_synth_to_ref": nn_distance(X_syn, X_te, rng=rng),
        "nn_dist_ref_to_ref": nn_distance(X_te, X_te, rng=rng),
        "churn_rate": (float(y_ref.mean()), float(y_syn.mean())),
    }
