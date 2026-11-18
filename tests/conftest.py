"""Shared test fixtures. Puts the project root on sys.path."""
import functools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def skip_if_not_implemented(fn):
    """Skip (not fail) a test whose code under test is still a NotImplementedError stub."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as exc:
            pytest.skip(f"not implemented yet: {exc or fn.__name__}")
    return wrapper


@pytest.fixture(scope="session")
def raw_df():
    from src.ingest import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def cleaned(raw_df):
    from src.clean import clean
    return clean(raw_df)
