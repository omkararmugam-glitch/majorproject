"""Network side of the knowledge base: the polite HTTP client, the collectors and the downloader.

It lives outside ``gridmind_rag`` on purpose: the RAG package has a hard rule (enforced by
``tests/test_gridmind_graph.py``) that its only network code is the LLM client. The offline parts (manifest, licence
rules, quality checks, build, status, report) are ``gridmind_rag.kb``.

    python -m scripts.kb_collect collect [seed|osti|openalex|iea_pvps|india|nist|all]
    python -m scripts.kb_collect download [--limit N] [--workers 8]
"""
