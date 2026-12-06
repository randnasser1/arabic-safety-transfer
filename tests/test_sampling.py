import numpy as np

from safetransfer.sampling import nested_stratified_sample


def labels(n=5000, pos_rate=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random(n) < pos_rate).astype(int)


def test_samples_are_nested():
    y = labels()
    for seed in range(5):
        prev = set()
        for k in [100, 500, 2000]:
            cur = set(nested_stratified_sample(y, k, seed))
            assert len(cur) == k
            assert prev <= cur
            prev = cur


def test_class_ratio_is_kept():
    y = labels(pos_rate=0.2)
    idx = nested_stratified_sample(y, 500, seed=1)
    assert abs(y[idx].mean() - y.mean()) < 0.01


def test_deterministic_and_seed_dependent():
    y = labels()
    a = nested_stratified_sample(y, 100, 3)
    assert np.array_equal(a, nested_stratified_sample(y, 100, 3))
    assert not np.array_equal(a, nested_stratified_sample(y, 100, 4))


def test_k_larger_than_pool_returns_everything():
    y = labels(n=50)
    assert np.array_equal(nested_stratified_sample(y, 100, 0), np.arange(50))


def test_rare_class_is_never_dropped():
    y = np.array([1] + [0] * 999)
    assert y[nested_stratified_sample(y, 100, 0)].sum() == 1
