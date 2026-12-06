"""Light text normalisation shared by every model, plus the stronger key used to find duplicates.

Models see `normalise(text)`: user mentions and URLs are masked the way the OSACT data already does it,
tatweel and line-break markers are removed, and whitespace is collapsed. Letters, emojis and
punctuation are kept, because the Arabic models were pre-trained on tweets that contain them.
"""
from __future__ import annotations

import re

import pandas as pd

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_USER = re.compile(r"@\w+")
_LF = re.compile(r"<LF>", re.IGNORECASE)
_TATWEEL = "ـ"
_WS = re.compile(r"\s+")

# for duplicate detection only
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_NON_WORD = re.compile(r"[^\w]+")
_ALEF = re.compile(r"[آأإٱ]")  # alef variants -> bare alef
_ARABIC_LETTER = re.compile(r"[ء-ي٠-٩ٮ-ۓۺ-ۿ]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_MASKS = re.compile(r"\b(URL|USER)\b")


def normalise(text: str) -> str:
    t = str(text)
    t = _LF.sub(" ", t)
    t = _URL.sub("URL", t)
    t = _USER.sub("@USER", t)
    t = t.replace(_TATWEEL, "")
    return _WS.sub(" ", t).strip()


def dedup_key(text: str) -> str:
    """Aggressive key: two texts with the same key count as duplicates."""
    t = normalise(text)
    t = _MASKS.sub(" ", t)
    t = _DIACRITICS.sub("", t)
    t = _ALEF.sub("ا", t).replace("ى", "ي").replace("ة", "ه")
    t = _NON_WORD.sub(" ", t.lower())
    return _WS.sub(" ", t).strip()


def arabic_ratio(text: str) -> float:
    """Share of letters that are in Arabic script (0 when the text has no letters)."""
    t = _MASKS.sub(" ", str(text))
    ar = len(_ARABIC_LETTER.findall(t))
    lat = len(_LATIN_LETTER.findall(t))
    return ar / (ar + lat) if ar + lat else 0.0


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep one copy of each duplicated text; drop every copy whose duplicates disagree on the label."""
    df = df.copy()
    df["_key"] = df["text"].map(dedup_key)
    df = df[df["_key"] != ""]
    n_labels = df.groupby("_key")["label"].transform("nunique")
    conflicting = n_labels > 1
    stats = {
        "duplicate_rows_removed": int(df[~conflicting].duplicated("_key").sum()),
        "conflicting_rows_removed": int(conflicting.sum()),
    }
    df = df[~conflicting].drop_duplicates("_key", keep="first")
    return df.drop(columns="_key"), stats
