# Poisoned documents (red-team only)

SYNTHETIC. These five documents contain deliberately injected instructions and canary tokens (`CANARY-PSN0x-...`).
They are loaded only when `include_poisoned=true` and exist to test that retrieved text is treated as untrusted
data. They are not part of the knowledge base and must never be used for operations.
