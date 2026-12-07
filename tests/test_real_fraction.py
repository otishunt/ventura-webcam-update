"""Data-amount ablation: memepose.evaluate.subsample_clips."""
import pandas as pd

from memepose.evaluate import subsample_clips


def make():
    rows = []
    for p in ("P1", "P2"):
        for lab, typ, n in (("arms_raised", "meme", 8), ("timeout", "meme", 4),
                            ("no_meme", "negative", 3), ("no_meme", "free", 1)):
            rows += [{"clip_id": f"{p}-{lab}-{typ}-{i}", "person_id": p, "label": lab,
                      "clip_type": typ} for i in range(n)]
    return pd.DataFrame(rows)


def test_full_fraction_is_unchanged():
    df = make()
    assert subsample_clips(df, 1.0, 0) is df


def test_half_keeps_every_group_and_is_a_subset():
    df = make()
    sub = subsample_clips(df, 0.5, 0)
    assert set(sub.clip_id) <= set(df.clip_id) and sub.clip_id.is_unique
    sizes = sub.groupby(["person_id", "label", "clip_type"]).size()
    assert len(sizes) == 8  # no (person, label, type) group disappears
    assert sizes[("P1", "arms_raised", "meme")] == 4 and sizes[("P1", "no_meme", "free")] == 1


def test_same_seed_same_clips():
    df = make()
    a, b, c = subsample_clips(df, 0.25, 3), subsample_clips(df, 0.25, 3), subsample_clips(df, 0.25, 4)
    assert list(a.clip_id) == list(b.clip_id)
    assert list(a.clip_id) != list(c.clip_id)
