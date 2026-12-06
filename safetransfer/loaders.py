"""Read each raw dataset into one schema: text, label (1 = offensive/abusive, 0 = not), orig_label, split.

`split` is "train" / "dev" / "test" for datasets with an official split, and None otherwise.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import pandas as pd


def _binarise(df: pd.DataFrame, positive: set, negative: set) -> pd.DataFrame:
    df = df.copy()
    df["orig_label"] = df["orig_label"].astype(str).str.strip()
    known = df["orig_label"].isin(positive | negative)
    df = df[known & df["text"].notna()]
    df["label"] = df["orig_label"].isin(positive).astype(int)
    if "split" not in df:
        df["split"] = None
    return df[["text", "label", "orig_label", "split"]].reset_index(drop=True)


def load_lhsab(d: Path) -> pd.DataFrame:
    df = pd.read_csv(d / "L-HSAB.tsv", sep="\t", quoting=csv.QUOTE_NONE, dtype=str, encoding="utf-8")
    df = df.rename(columns={"Tweet": "text", "Class": "orig_label"})
    return _binarise(df, {"abusive", "hate"}, {"normal"})


def load_thsab(d: Path) -> pd.DataFrame:
    df = pd.read_excel(d / "T-HSAB.xlsx", header=None, dtype=str)
    df = df.iloc[:, :2]
    df.columns = ["text", "orig_label"]
    return _binarise(df, {"abusive", "hate"}, {"normal"})


def load_darija(d: Path) -> pd.DataFrame:
    df = pd.read_csv(d / "darija_v3.csv", dtype=str, encoding="utf-8-sig")
    df = df.rename(columns={"label": "orig_label"})
    return _binarise(df, {"1"}, {"0"})


def load_saudi(d: Path) -> pd.DataFrame:
    df = pd.read_csv(d / "saudi_arabic.csv", dtype=str, encoding="utf-8")
    df = df.rename(columns={"tweet": "text", "label": "orig_label"})
    return _binarise(df, {"offensive"}, {"not"})


def load_egypt17(d: Path) -> pd.DataFrame:
    df = pd.read_excel(d / "TweetClassification-Summary.xlsx", sheet_name=0, dtype=str)
    df = df.rename(columns={"aggregatedAnnotation": "orig_label"})
    # 0 = clean, -1 = offensive, -2 = obscene
    return _binarise(df, {"-1", "-2"}, {"0"})


def _read_osact(path: Path, n_cols: int) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, quoting=csv.QUOTE_NONE, dtype=str, encoding="utf-8").iloc[:, :n_cols]


def load_osact22(d: Path) -> pd.DataFrame:
    parts = []
    for split, fname in [("train", "train.txt"), ("dev", "dev.txt")]:
        df = _read_osact(d / fname, 3)
        df.columns = ["id", "text", "orig_label"]
        df["split"] = split
        parts.append(df)
    test = _read_osact(d / "test-tweets.txt", 2)
    test.columns = ["id", "text"]
    gold = pd.read_csv(d / "test-taskA-gold-labels.txt", header=None, dtype=str)[0]
    if len(gold) != len(test):
        raise ValueError(f"OSACT2022 test has {len(test)} tweets but {len(gold)} gold labels")
    test["orig_label"] = gold.values
    test["split"] = "test"
    parts.append(test)
    return _binarise(pd.concat(parts, ignore_index=True), {"OFF"}, {"NOT_OFF"})


def load_mpold(d: Path) -> pd.DataFrame:
    df = pd.read_excel(d / "mpold.xlsx", dtype=str)
    df = df.rename(columns={"Comment": "text", "Majority_Label": "orig_label"})
    return _binarise(df, {"Offensive"}, {"Non-Offensive"})


def load_olid(d: Path) -> pd.DataFrame:
    parts = []
    for split, fname in [("train", "train.parquet"), ("dev", "validation.parquet"), ("test", "test.parquet")]:
        df = pd.read_parquet(d / fname)
        df["orig_label"] = df["label"].astype(str)  # TweetEval: 1 = offensive
        df["split"] = split
        parts.append(df[["text", "orig_label", "split"]])
    return _binarise(pd.concat(parts, ignore_index=True), {"1"}, {"0"})


def load_hatexplain(d: Path) -> pd.DataFrame:
    data = json.loads((d / "dataset.json").read_text(encoding="utf-8"))
    divisions = json.loads((d / "post_id_divisions.json").read_text(encoding="utf-8"))
    split_of = {pid: ("dev" if s == "val" else s) for s, ids in divisions.items() for pid in ids}
    rows = []
    for pid, post in data.items():
        votes = pd.Series([a["label"] for a in post["annotators"]]).value_counts()
        if votes.iloc[0] < 2:  # no majority among the three annotators
            continue
        rows.append({"text": " ".join(post["post_tokens"]), "orig_label": votes.index[0], "split": split_of.get(pid)})
    df = pd.DataFrame(rows)
    return _binarise(df[df["split"].notna()], {"hatespeech", "offensive"}, {"normal"})


LOADERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "lhsab": load_lhsab,
    "thsab": load_thsab,
    "darija": load_darija,
    "saudi": load_saudi,
    "egypt17": load_egypt17,
    "osact22": load_osact22,
    "mpold": load_mpold,
    "olid": load_olid,
    "hatexplain": load_hatexplain,
}


def load_raw(name: str, raw_dir: Path) -> pd.DataFrame:
    return LOADERS[name](raw_dir / name)
