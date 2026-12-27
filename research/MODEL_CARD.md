# Experimental model card | Udaipur

Task is conversion from simultaneous irradiance, temperature and wind to synthetic power. The current reproducible paired data and candidate.joblib are stored in artifacts/research/udaipur_bundle_v2. The first run under artifacts/research/udaipur_17dec included timing metadata. Hashes appear in results/manifest.json. No model is copied into artifacts/sites. Only load artifacts from a trusted run.

Use for supervised experiments on the same feature schema and time units. Feature order, estimator objects and settings are in the candidate bundle. A residual estimator requires adding the physical baseline back to its prediction, then applying declared limits. A model's physical contribution cannot be inferred from permutation scores, particularly for correlated inputs.

See RESULTS.md for paired metrics, the count of pre-constraint violations and the limitation of comparing AC production with DC reference power. No suitability established for weather forecasting, independent plants, causal maintenance diagnosis or equipment operation. Future release gates include a fitted AC control, daylight error, OOD behavior, practical benefit, latency, memory, site-separated coverage and human review.
