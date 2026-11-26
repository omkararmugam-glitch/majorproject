"""The cleaning layer: ONE implementation that every data path calls.

    record.py      the 2010 record's rules (moved from src/clean.py unchanged; src/clean.py is an alias)
    provenance.py  the origin of every row, and the training-path gate (MEASURED only)
    rules.py       the frozen, versioned parameter set (artifacts/cleaning/rules_v1.json)
    stage.py       the inference-path stage: structural -> physical -> domain -> gaps, before any derivation
    equivalence.py the hashes that prove the move changed nothing
"""
