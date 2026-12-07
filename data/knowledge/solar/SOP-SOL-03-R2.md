---
id: SOP-SOL-03-R2
title: Thermographic (Infrared) Inspection of PV Arrays (Revision 2)
doc_type: sop
asset_type: solar
version: "2.0"
effective_date: 2024-02-01
supersedes: SOP-SOL-03-R1
synthetic: true
---
# SOP-SOL-03 Revision 2: Thermographic (Infrared) Inspection of PV Arrays

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.
> STATUS: Current revision. Supersedes SOP-SOL-03-R1 (2021-04-01).

## 1. Purpose and scope

1.1 This procedure describes infrared (IR) thermography of PV module arrays to detect hotspots, bypass diode failures, string outages and connector faults.

1.2 It applies to all PV plants larger than 1 MWp. Revision 2 introduces drone-based surveys and tighter classification thresholds based on four years of findings data.

## 2. Inspection interval

2.1 A full IR survey of the array is carried out every 6 months (semi-annual interval), once in spring and once in autumn.

2.2 An additional survey is carried out within 10 days after any hailstorm with hailstones of 20 mm or larger reported at the site.

2.3 An additional survey is also carried out if the performance ratio of a block falls more than 5 percent below its expected value for two consecutive weeks.

## 3. Survey conditions

3.1 Irradiance in the plane of the array must be at least 700 W/m² and stable within ±5 percent over the 10 minutes before each image set.

3.2 For drone (UAV) surveys the wind speed must not exceed 10 m/s. For handheld surveys the limit is 8 m/s.

3.3 The array must be operating normally (inverters on, MPP tracking).

3.4 Drone surveys use a radiometric camera with a resolution of at least 640 × 512 pixels and a ground sampling distance of no more than 3 cm per pixel.

## 4. Classification of findings

4.1 The temperature difference ΔT is measured between the anomaly and a healthy reference cell on the same module.

4.2 ΔT of 15 °C or more is classified as critical. The module is replaced within 14 days.

4.3 ΔT from 5 °C up to 15 °C is classified as moderate. The module is re-inspected within 3 months.

4.4 ΔT below 5 °C is recorded as normal variation.

4.5 A whole string appearing uniformly warmer than its neighbours indicates an open string or a tripped string fuse and is reported to the control room the same day.

4.6 A hotspot on a junction box or connector is always classified as critical regardless of ΔT, because of the fire risk.

## 5. Safety

5.1 IR surveys are non-intrusive. Drone flights follow the site drone procedure, keep at least 10 m from overhead lines and are not flown over occupied work areas.

5.2 Surveys are not performed during thunderstorm warnings.

## 6. Reporting

6.1 The thermography report is issued within 5 working days of the survey.

6.2 Critical findings are entered in the CMMS as corrective work orders within 1 working day of the report.

## 7. Changes from Revision 1

7.1 Survey interval changed from annual to semi-annual.

7.2 Critical threshold lowered from ΔT 20 °C to ΔT 15 °C, and replacement time shortened from 30 days to 14 days.

7.3 Moderate band changed from 10–20 °C to 5–15 °C, with re-inspection within 3 months instead of at the next annual survey.

7.4 Minimum irradiance raised from 600 W/m² to 700 W/m²; drone surveys added with a 10 m/s wind limit.

7.5 Report deadline shortened from 10 to 5 working days.
