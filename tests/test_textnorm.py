import pandas as pd

from safetransfer.textnorm import arabic_ratio, dedup_key, dedupe, normalise

GOOD_MORNING = "صباح الخير"
WELCOME = "مرحبا بكم"


def test_normalise_masks_users_urls_and_line_breaks():
    t = normalise(f"@someone {GOOD_MORNING}<LF>https://example.com/x  ")
    assert t == f"@USER {GOOD_MORNING} URL"


def test_normalise_removes_tatweel():
    assert normalise("صبـــاح") == "صباح"


def test_dedup_key_ignores_diacritics_alef_forms_punctuation_and_masks():
    assert dedup_key("أهلاً!!") == dedup_key("اهلا")
    assert dedup_key(f"@a {WELCOME} http://x.y") == dedup_key(f"@b {WELCOME}")


def test_arabic_ratio():
    assert arabic_ratio(GOOD_MORNING) == 1.0
    assert arabic_ratio("sba7 lkhir") == 0.0
    assert arabic_ratio("@USER URL") == 0.0
    assert 0.4 < arabic_ratio("صباح sbah") < 0.6


def test_dedupe_keeps_one_copy_and_drops_conflicts():
    df = pd.DataFrame(
        {
            "text": [GOOD_MORNING, GOOD_MORNING + "!", WELCOME, WELCOME, "شكرا"],
            "label": [0, 0, 0, 1, 1],
        }
    )
    out, stats = dedupe(df)
    assert sorted(out["text"]) == sorted([GOOD_MORNING, "شكرا"])
    assert stats == {"duplicate_rows_removed": 1, "conflicting_rows_removed": 2}
