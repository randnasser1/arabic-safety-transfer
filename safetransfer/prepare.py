"""Clean, de-duplicate and split every dataset into data/processed/<name>/{train,dev,test}.parquet.

    python -m safetransfer.prepare            # all downloaded datasets
    python -m safetransfer.prepare lhsab      # one dataset

Datasets without an official split are cleaned, de-duplicated, then given a stratified 70/10/20 split
(fixed seed). For datasets with an official split, the test set is kept exactly as released; train/dev
are cleaned and de-duplicated, and any train/dev item that duplicates a test item is removed.
Prints counts only, never text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import registry
from .loaders import load_raw
from .textnorm import arabic_ratio, dedup_key, dedupe, normalise

SPLIT_SEED = 13
MIN_ARABIC_RATIO = 0.5


def split_unofficial(df: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    dev, test = train_test_split(rest, test_size=2 / 3, stratify=rest["label"], random_state=seed)
    return pd.concat([train.assign(split="train"), dev.assign(split="dev"), test.assign(split="test")])


def prepare_one(name: str, raw_dir: Path, out_dir: Path) -> dict:
    spec = registry.get(name)
    df = load_raw(name, raw_dir)
    stats = {"dataset": name, "region": spec.region, "rows_raw": len(df)}
    df["text"] = df["text"].map(normalise)
    # an official test set is kept exactly as released, so scores stay comparable with published ones
    frozen = (df["split"] == "test") if spec.official_split else pd.Series(False, index=df.index)
    df = df[frozen | (df["text"].str.len() > 0)]
    frozen = frozen.loc[df.index]

    if spec.language == "ar":
        keep = frozen | (df["text"].map(arabic_ratio) >= MIN_ARABIC_RATIO)
        stats["non_arabic_script_removed"] = int((~keep).sum())
        df = df[keep]

    if spec.official_split:
        test = df[df["split"] == "test"]
        test_keys = set(test["text"].map(dedup_key))
        parts = []
        for split in ["train", "dev"]:
            part, s = dedupe(df[df["split"] == split])
            for k, v in s.items():
                stats[k] = stats.get(k, 0) + v
            leak = part["text"].map(dedup_key).isin(test_keys)
            stats["test_duplicates_removed_from_train_dev"] = stats.get("test_duplicates_removed_from_train_dev", 0) + int(leak.sum())
            parts.append(part[~leak])
        df = pd.concat(parts + [test])
    else:
        df, s = dedupe(df)
        stats.update(s)
        df = split_unofficial(df)

    df = df.reset_index(drop=True)
    df["id"] = [f"{name}-{i:06d}" for i in range(len(df))]
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)
    for split in ["train", "dev", "test"]:
        part = df[df["split"] == split][["id", "text", "label"]]
        part.to_parquet(target / f"{split}.parquet", index=False)
        stats[f"n_{split}"] = len(part)
        stats[f"pos_rate_{split}"] = round(float(part["label"].mean()), 3) if len(part) else None
    (target / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args(argv)

    names = args.datasets or [n for n in registry.DATASETS if (args.raw_dir / n).exists()]
    for name in names:
        prepare_one(name, args.raw_dir, args.out_dir)
        print(f"prepared {name}")
    # summarise every prepared dataset, not only the ones prepared in this call
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.out_dir.glob("*/stats.json"))]
    order = {n: i for i, n in enumerate(registry.DATASETS)}
    table = pd.DataFrame(rows).set_index("dataset").sort_index(key=lambda idx: idx.map(order))
    cols = ["region", "rows_raw", "non_arabic_script_removed", "duplicate_rows_removed", "conflicting_rows_removed",
            "test_duplicates_removed_from_train_dev", "n_train", "n_dev", "n_test", "pos_rate_train", "pos_rate_test"]
    table = table.reindex(columns=[c for c in cols if c in table.columns])
    print(table.fillna("").to_string())
    table.to_csv(args.out_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
