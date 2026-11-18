"""Cleaning flags but never deletes."""
from src.config import CFG


def test_row_count_preserved(raw_df, cleaned):
    df, report = cleaned
    assert len(df) == len(raw_df) == report.rows_in == report.rows_out


def test_null_target_rows_never_trainable(cleaned):
    df, _ = cleaned
    assert not df.loc[df[CFG.TARGET].isna(), "is_trainable"].any()


def test_no_flagged_row_is_trainable(cleaned):
    df, _ = cleaned
    assert not df.loc[df["quality_flag"] != "", "is_trainable"].any()
