# Evaluating physical residuals and horizon-specific blending in GridMind AI

Working draft. Exploratory results only.

## Abstract

We separate the task of converting concurrent solar observations to power from the task of predicting future hourly generation using historical measurements. A synthetic conversion experiment favored residual learning. A public meter backtest found no average benefit from validation-selected daily weights over a fixed mixture. The distinction is important when interpreting dashboard accuracy.

## Introduction

Forecast dashboards combine output from data cleaning, weather services, plant models and evidence retrieval. Evaluation must identify which input was available at issuance and which metric belongs to each task.

## Related work

Mayer (2022) compared hybrid conversion chains. Nagy et al. (2016) examined probabilistic ensembles in an energy forecasting competition. Lewis et al. (2020) and Asai et al. (2023) motivate explicit retrieval and verification controls. See the linked review for sources and differences in task scope.

## Research gaps

It remains unclear whether physical correction transfers to genuinely forecast weather or whether a lead-dependent calibration rule generalizes to a new season. Independent evidence for domain-specific citation accuracy is also missing.

## Proposed methodology

Use the site's physical prediction as an offset for a learned residual. For the separate hourly meter task, blend an available prior-day value with its same-hour trailing average. Use validation data to choose weights and separate calibration data for intervals.

## System architecture

The dashboard and API share Python domain modules. SQLite stores issues and observations. A separate local worker can issue rolling profiles. The agent routes read-only evidence tools and document retrieval. No language model supplies the meter predictions.

## Experimental setup

The synthetic conversion experiment uses a chronological 60/20/20 split. The public OPSD experiment evaluates nine PV channels with nine native hourly leads, embargoed at each boundary. Matched absolute losses use paired day resampling. [Protocol](EXPERIMENTAL_DESIGN.md).

## Results

Synthetic conditional MAE was 14.98 W for residual learning versus 67.97 W for declared physics. On OPSD the mean hourly absolute error was 0.46029 kWh for the adaptive blend and 0.45489 for fixed weights. Nominal 90% intervals covered 87.13% on average. [Tables and limitations](RESULTS.md).

## Ablation studies

Direct ML yielded 31.08 W on the synthetic block. The validation-selected ensemble yielded 20.60 W. Historical reranking lost more first hits than it gained. Cross-site transfer, agent ablations, probabilistic tree comparisons and human-graded answer quality are pending.

## Discussion

The conversion result could arise from learning missing AC losses. The adaptive blend may respond to seasonal conditions in validation that do not persist. These explanations remain hypotheses. The study does not identify causal mechanisms.

## Limitations

The synthetic source, previously inspected data, common weather across meters, interval dependence and lack of weather-vintage archives limit generalization. Equipment diagnosis is untested. Independent replication and human review are pending.

## Conclusion

Retain the operational defaults. The next confirmatory comparison requires independently metered sites, issue-time weather and a locked analysis plan. No novelty or deployment claim is made.

## Verified references

[Mayer 2022](https://doi.org/10.1016/j.rser.2022.112772), [Nagy et al. 2016](https://doi.org/10.1016/j.ijforecast.2015.11.013), [Lewis et al. 2020](https://arxiv.org/abs/2005.11401), [Asai et al. 2023](https://arxiv.org/abs/2310.11511), [OPSD 2020](https://data.open-power-system-data.org/household_data/2020-04-15/). Full notes in [literature review](LITERATURE_REVIEW.md).
