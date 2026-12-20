import math

import numpy as np

from llmverify import stats
from llmverify.client import sanitize_url


def test_kl_identical_is_zero():
    p = {"a": -0.1, "b": -2.0, "c": -3.0}
    kl, j = stats.kl_overlap(p, dict(p))
    assert kl < 1e-9 and j == 1.0


def test_kl_disjoint():
    kl, j = stats.kl_overlap({"a": -0.1}, {"b": -0.1})
    assert math.isinf(kl) and j == 0.0


def test_mmd_same_vs_different():
    rng = np.random.default_rng(1)
    words_a = ["cat", "dog", "bird", "fish", "horse"]
    words_b = ["server", "cluster", "node", "pod", "volume"]

    def sample(words, k):
        return {"g": [" ".join(rng.choice(words, 6)) for _ in range(k)]}

    same = stats.mmd_test(sample(words_a, 30), sample(words_a, 30), n_perm=500, rng=rng)
    diff = stats.mmd_test(sample(words_a, 30), sample(words_b, 30), n_perm=500, rng=rng)
    assert same["p_value"] > 0.01
    assert diff["p_value"] < 0.01
    assert diff["similarity"] < same["similarity"]


def test_sanitize_url_strips_secrets():
    assert sanitize_url("https://user:secret@api.x.com:8443/v1/?key=abc#f") == "https://api.x.com:8443/v1"
