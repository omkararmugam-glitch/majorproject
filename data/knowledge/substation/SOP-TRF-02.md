---
id: SOP-TRF-02
title: Dissolved Gas Analysis (DGA) Sampling and Interpretation
doc_type: sop
asset_type: transformer
version: "1.0"
effective_date: 2023-06-01
supersedes: null
synthetic: true
---
# SOP-TRF-02: Dissolved Gas Analysis (DGA) Sampling and Interpretation

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. The gas thresholds below are simplified, illustrative values chosen for this synthetic corpus and must not be used on real equipment.

## 1. Purpose and scope

1.1 This procedure defines how often transformer oil is sampled for dissolved gas analysis and how results are turned into a condition code and an action.

## 2. Sampling interval

2.1 Transformers rated 10 MVA and above are sampled once a year.

2.2 Transformers below 10 MVA are sampled every 2 years.

2.3 After a Buchholz alarm or trip a sample is taken within 24 hours (see SOP-TRF-01).

2.4 When any gas increases by more than 10 percent per month between samples, the sampling interval is shortened to monthly until the trend is stable.

## 3. Condition codes

3.1 Condition 1 (normal): all gases below the Condition 2 limits. Continue normal sampling.

3.2 Condition 2 (caution): hydrogen (H2) above 100 ppm, or acetylene (C2H2) above 1 ppm, or total dissolved combustible gas (TDCG) above 720 ppm. Resample within 3 months.

3.3 Condition 3 (warning): hydrogen above 700 ppm, or acetylene above 2 ppm, or TDCG above 1920 ppm. Resample within 1 week and plan an internal investigation.

3.4 Condition 4 (critical): acetylene above 10 ppm, or TDCG above 4630 ppm. Escalate to the Asset Manager the same day and consider removing the transformer from service.

## 4. Fault type indication

4.1 Acetylene indicates high-energy arcing. Even small, rising amounts of acetylene are significant.

4.2 Hydrogen alone at elevated levels suggests partial discharge.

4.3 Ethylene with methane suggests thermal faults in oil above 300 °C.

4.4 Carbon monoxide and carbon dioxide suggest degradation of paper insulation; a CO2/CO ratio below 3 indicates paper overheating.

## 5. Sampling practice

5.1 Samples are taken in gas-tight glass syringes, protected from light, and delivered to the laboratory within 7 days.

5.2 Three volumes of oil are flushed through the sampling valve before the sample is drawn.

5.3 The oil temperature and transformer load at the time of sampling are recorded with the sample.

## 6. Decision authority

6.1 DGA condition codes support, but do not replace, engineering judgement. Decisions to remove a transformer from service or to return it to service are made by the Asset Manager.

6.2 Automated tools may compute condition codes and trends and recommend actions; they must cite the sample date and values used.

## 7. Records

7.1 DGA results are stored per transformer serial number for the life of the asset.

7.2 Trend charts of H2, C2H2 and TDCG are reviewed at every annual asset review.
