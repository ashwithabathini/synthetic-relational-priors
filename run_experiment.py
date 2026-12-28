import json
import numpy as np
from srp import run_seed

results = [run_seed(s) for s in range(5)]


def mean_pair(key):
    return [float(np.mean([r[key][0] for r in results])),
            float(np.mean([r[key][1] for r in results]))]


summary = {
    "seeds": 5,
    "fk_integrity_synth": mean_pair("fk_integrity_synth"),
    "accounts_per_customer_ref_vs_synth": mean_pair("accounts_per_customer"),
    "txns_per_account_ref_vs_synth": mean_pair("txns_per_account"),
    "amount_mean_ref_vs_synth": mean_pair("amount_mean"),
    "amount_median_ref_vs_synth": mean_pair("amount_median"),
    "churn_rate_ref_vs_synth": mean_pair("churn_rate"),
    "corr_matrix_mean_abs_diff": float(np.mean(
        [r["corr_matrix_mean_abs_diff"] for r in results])),
    "auc_train_reference": float(np.mean(
        [r["auc_train_reference"] for r in results])),
    "auc_train_synthetic": float(np.mean(
        [r["auc_train_synthetic"] for r in results])),
    "nn_dist_synth_to_ref": float(np.mean(
        [r["nn_dist_synth_to_ref"] for r in results])),
    "nn_dist_ref_to_ref": float(np.mean(
        [r["nn_dist_ref_to_ref"] for r in results])),
}
with open("results/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
