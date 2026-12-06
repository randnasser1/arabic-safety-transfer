import numpy as np
import pandas as pd

from safetransfer import metrics
from safetransfer.prepare import split_unofficial
from safetransfer.run import expand


def test_perfect_and_inverted_predictions():
    y = np.array([0, 0, 1, 1])
    assert metrics.compute(y, [0.1, 0.2, 0.8, 0.9])["macro_f1"] == 1.0
    m = metrics.compute(y, [0.9, 0.8, 0.2, 0.1])
    assert m["macro_f1"] == 0.0 and m["auroc"] == 0.0


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.6 + rng.random(400) * 0.5, 0, 1)
    lo, hi = metrics.bootstrap_ci(y, p, n_boot=200)
    assert lo <= metrics.compute(y, p)["macro_f1"] <= hi


def test_split_is_stratified_disjoint_and_70_10_20():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(1000)], "label": [int(i % 4 == 0) for i in range(1000)]})
    out = split_unofficial(df)
    sizes = out["split"].value_counts()
    assert (sizes["train"], sizes["dev"], sizes["test"]) == (700, 100, 200)
    assert out["text"].is_unique
    assert out.groupby("split")["label"].mean().between(0.24, 0.26).all()


CFG = {
    "targets": ["lhsab", "thsab"],
    "seeds": [0, 1],
    "experiments": [
        {"name": "ar_fewshot", "models": ["marbert"], "shots": [0, 100, "full"]},
        {"name": "translate_test", "models": ["roberta"], "source": "olid", "shots": [0, 100], "translate": ["nllb_dialect"]},
        {"name": "cross_dialect", "models": ["marbert"], "source": "lodo", "shots": [0, 100]},
        {"name": "en_zeroshot", "models": ["xlmr"], "source": "olid", "shots": [0]},
        {"name": "en_then_ar", "models": ["xlmr"], "source": "olid", "shots": [100]},
    ],
}


def test_grid_skips_invalid_runs_and_ids_are_unique():
    runs, skipped = expand(CFG)
    ids = [r.run_id for r in runs]
    assert len(ids) == len(set(ids))
    assert not any(r.source is None and r.k == 0 for r in runs)  # nothing to train on
    assert not any(r.mt and r.k != 0 for r in runs)  # translate-test is zero-shot only
    assert len(skipped) == 2 * 2 + 2 * 2  # ar_fewshot k=0 and translate_test k=100, per target and seed


def test_stage1_is_shared_across_targets_except_for_lodo():
    runs, _ = expand(CFG)
    en = {r.stage1_key for r in runs if r.source == "olid" and r.model == "xlmr"}
    assert len(en) == 2  # one English model per seed, reused for both targets and both experiments
    lodo = {r.stage1_key for r in runs if r.source == "lodo"}
    assert len(lodo) == 2 * 2  # leave-one-out pool differs per target
