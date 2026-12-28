import numpy as np
from srp import (customer_features, estimate_priors, fk_integrity,
                 generate_from_priors, generate_reference)


def small_db():
    rng = np.random.default_rng(0)
    return generate_reference(800, rng), rng


def test_reference_fk_integrity():
    db, _ = small_db()
    assert fk_integrity(db) == (1.0, 1.0)


def test_synthetic_fk_integrity():
    db, rng = small_db()
    synth = generate_from_priors(estimate_priors(db), 800, rng)
    assert fk_integrity(synth) == (1.0, 1.0)


def test_cardinality_preserved():
    db, rng = small_db()
    synth = generate_from_priors(estimate_priors(db), 2000, rng)
    ref_ratio = len(db["accounts"]) / len(db["customers"])
    syn_ratio = len(synth["accounts"]) / len(synth["customers"])
    assert abs(ref_ratio - syn_ratio) < 0.35


def test_customer_features_shape():
    db, _ = small_db()
    X, y = customer_features(db)
    assert X.shape == (800, 8)
    assert set(np.unique(y)) <= {0, 1}


def test_priors_segment_mix_sums_to_one():
    db, _ = small_db()
    priors = estimate_priors(db)
    assert abs(priors["seg_p"].sum() - 1.0) < 1e-9
    assert abs(priors["cat_p"].sum() - 1.0) < 1e-9
