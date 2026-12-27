# Evidence review | initial studies

This is a targeted selection for the first experiments. Article links were checked on 17 December 2026. Results below belong to their authors. GridMind has not replicated these papers.

## PV conversion and probabilistic energy

**Martin Janos Mayer (2022). [Benefits of physical and machine learning hybridization for photovoltaic power forecasting](https://doi.org/10.1016/j.rser.2022.112772).** Fourteen Hungarian plants, day-ahead numerical weather prediction. The comparison spans optimized physical model chains, machine learning and combined predictors, with MAE and RMSE objectives. Under the two-year training condition, the best physically enriched variant reported MAE reductions of 5.2% versus optimized physics and 10.4% versus pure ML. Input quality and available years matter. These numbers do not predict the benefit of a GridMind residual model. Full reproduction requires aligned forecasts and plant data. Motivates testing tilted irradiance and separate physics and ML controls.

**Gabor I. Nagy, Gergo Barta, Sandor Kazi, Gyula Borbely and Gabor Simon (2016). [GEFCom2014: Probabilistic solar and wind power forecasting using a generalized additive tree ensemble approach](https://doi.org/10.1016/j.ijforecast.2015.11.013).** Competition solar and wind data, probabilistic tree ensembles combining boosting and quantile forests. Pinball loss measures quantile errors. The authors report competitive combined forecasts. Exact component-level scores remain unextracted. Benchmark inputs and original preprocessing are needed for replication. GridMind should compare the quantile models on identical leads and preserve the data vintage.

## Grounded generation and adaptive retrieval

**Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel and Douwe Kiela (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).** Dense retrieval over Wikipedia plus sequence generation. Open-domain QA evaluations include Natural Questions and TriviaQA with exact match against parametric and retrieve-and-read systems. The authors report improvements on several QA benchmarks. Reproduction needs the correct corpus snapshot and checkpoints. QA performance cannot certify engineering recommendations. Motivates recording retrieval evidence independently of answer generation.

**Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil and Hannaneh Hajishirzi (2023 preprint). [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511).** Adaptive retrieval and trained critiques across QA, verification and long-form generation, compared with parametric and fixed retrieval alternatives. The paper reports better factuality and citation behavior on several tasks. Evaluation includes task accuracy and citation measures. Reproduction requires trained retrieval and critique components. A routed LangGraph workflow is a different method. Test whether routing saves calls without sacrificing support.

## Pending review

Cross-site transfer, residual-specific forecasting, archived weather ensembles, incident detection, degradation, maintenance, GraphRAG, conflict resolution and renewable decision support need dedicated searches and reproducibility assessments. No novelty or publication-level comparison is claimed. Exclude placeholder references in docs/related_work.md until independently verified.
