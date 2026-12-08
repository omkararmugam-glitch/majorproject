"""Shared test fixtures. Puts the project root on sys.path."""
import functools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_terminal_summary(terminalreporter):
    """The smoke matrix's totals (tests/test_smoke_matrix.py): combinations run, failed, and the distinct failures."""
    mod = sys.modules.get("tests.test_smoke_matrix")
    lines = mod.summary() if mod is not None else []
    if lines:
        terminalreporter.section("smoke matrix")
        for line in lines:
            terminalreporter.write_line(line)


def skip_if_not_implemented(fn):
    """Skip (not fail) a test whose code under test is still a NotImplementedError stub."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as exc:
            pytest.skip(f"not implemented yet: {exc or fn.__name__}")
    return wrapper


@pytest.fixture(autouse=True)
def _coordinate_sharing(monkeypatch, tmp_path):
    """Tests run with no person to answer the coordinate notice (src.privacy): sharing is 'always' unless a test sets
    otherwise (tests/test_privacy.py), and the setting file is a temporary one, never data/privacy.json."""
    monkeypatch.setenv("SOLAR_COORDINATE_SHARING", "always")
    import src.privacy as P
    monkeypatch.setattr(P, "FILE", tmp_path / "privacy.json")


@pytest.fixture(scope="session")
def raw_df():
    """The bundled file in its OWN column names."""
    from src.ingest import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def bundled():
    """(canonical frame, confirmed mapping with detected leakage) of the bundled file."""
    from src.ingest import load_bundled
    return load_bundled()


@pytest.fixture(scope="session")
def leakage_columns(bundled):
    return set(bundled[1].leakage)


@pytest.fixture(scope="session")
def cleaned(bundled):
    from src.clean import frozen_clean
    from src.cleaning.provenance import Provenance, tag
    from src.config import CFG
    df, mapping = bundled
    out, report = frozen_clean(df, mapping, CFG.FROZEN_EVALUATION_SITE_ID)
    return tag(out, Provenance.MEASURED), report            # the bundled 2010 workbook: on-site instruments
