# Site and array inference (Task 1)

**The dataset records no coordinates. Everything below is INFERRED from the data, not supplied.**

## Result

| Parameter | Inferred | Uncertainty |
|---|---|---|
| Latitude | **28.5° N** | geometry alone: 28–36°; with ERA5 agreement: 27.5–29.0° |
| Longitude | **77.2° E** | geometry alone (at UTC+5.5): 74.2–78.0°; with ERA5: 76.2–77.8° |
| Tilt | **33°** | 25–41° (lat/lon fixed) |
| Azimuth | 180° (assumed; scan best 180°) | improvement from fitting it: 0.0 % |
| Gt is | **plane-of-array (POA)** | horizontal RMSE 129 vs tilted 79 W/m² at the site |
| `time` column | **local standard time, UTC+5.5**, no daylight saving | see time-zone test |

Uncertainty regions are the parameter sets whose objective lies within 5 % of the best (geometry: clear-sky RMSE; ERA5: combined correlation).

## Stage 1 — geometric fit to the clear-day envelope

43 clear days (2615 samples; up to 4 per month, the smoothest near-complete days). Objective: RMSE of observed Gt − k × modelled clear-sky irradiance (Ineichen, isotropic transposition to (tilt, 180°), free scale k, Linke turbidity as a nuisance). Tilt 0 is the GHI hypothesis. Grid: 7293 coarse + 6069 fine candidates.

Best point: 32.0° N, 76.50° E, tilt 41°, TL 4.5, k = 0.980, RMSE 77.7 W/m². Best horizontal fit: RMSE 81.9 W/m² at an implausible 10° N (1.05× the tilted RMSE).

**Latitude and tilt trade off** (both set how high the sun stands relative to the plane), so geometry alone leaves latitude within 28–36°. Longitude is tight given the UTC offset.

## Stage 2 — time zone (clock time fixes only longitude − 15° × UTC offset)

Each candidate offset implies a longitude with identical solar time. ERA5 at each is correlated with the measured day-to-day weather (daily anomalies from the monthly mean, local 10:00–15:00): only the true location shares the cloud and temperature history.

| UTC offset | Implied longitude | r (irradiance anomaly) | r (temperature anomaly) | mean abs Tamb − T2m by month | ERA5 hottest month |
|---|---|---|---|---|---|
| +0 | -6.00 | -0.085 | 0.108 | 16.5 °C | 7 |
| +3 | 39.00 | 0.048 | -0.088 | 5.3 °C | 8 |
| +4 | 54.00 | -0.111 | 0.139 | 5.0 °C | 7 |
| +5 | 69.00 | 0.067 | 0.436 | 9.5 °C | 6 |
| +5.5 | 76.50 | 0.435 | 0.677 | 3.2 °C | 5 |
| +6 | 84.00 | 0.115 | 0.307 | 22.4 °C | 7 |
| +7 | 99.00 | 0.021 | 0.193 | 29.0 °C | 7 |

Chosen: **UTC+5.5**. The pure-UTC interpretation (longitude ≈ -6°) shows no weather agreement and a climate 16 °C off; it is rejected.

## Stage 3 — location inside the geometric region (ERA5 weather agreement)

Rule: max (r_irradiance_anomaly + r_temperature_anomaly) over ERA5 points inside the geometric 5 % region. Top candidates:

| Lat | Lon | r irradiance | r temperature | mean abs monthly Tamb bias | ERA5 max T2m |
|---|---|---|---|---|---|
| 28.5 | 77.25 | 0.691 | 0.942 | 1.0 °C | 45.0 °C |
| 28.0 | 77.25 | 0.694 | 0.933 | 1.4 °C | 45.9 °C |
| 28.5 | 76.75 | 0.680 | 0.938 | 1.3 °C | 45.7 °C |
| 28.0 | 76.75 | 0.686 | 0.929 | 1.5 °C | 46.1 °C |
| 28.0 | 77.75 | 0.669 | 0.927 | 1.2 °C | 44.9 °C |
| 28.5 | 77.75 | 0.664 | 0.931 | 1.0 °C | 44.7 °C |
| 28.0 | 76.50 | 0.669 | 0.921 | 1.4 °C | 45.8 °C |
| 29.0 | 77.25 | 0.653 | 0.928 | 0.6 °C | 44.5 °C |

Chosen location inside the geometric region: yes. Tilt refit at that location: 33° (RMSE 78.6 W/m²).

## Climate consistency

Data: max Tamb 46.79 °C; hottest month by mean daylight Tamb = 5 (37.1 °C); coldest = 1 (15.8 °C); lowest mean Gt in month 8 (411 W/m²).

ERA5 at the inferred site: hottest month 5, maximum 2-m temperature 45.0 °C, monthly-mean bias vs daylight Tamb 1.0 °C. A hot pre-monsoon May, a cool dry January and a monsoon irradiance minimum in July–August are the signature of the north-western Indian plains. **Consistent.** (ERA5's 2-m maximum is lower than the station's because the station reads daylight air near a sunlit test rack and ERA5 averages a ~30 km cell.)

![envelope](figures/site_envelope.png)

## Caveat — coordinate-selection circularity

Stage 3 chose the location partly by MAXIMISING ERA5 agreement with the measured record, and the Tier 2 experiment then measures ERA5's error at that same location. Tier 2 is therefore mildly optimistic by construction. A second, independent optimism: hours where ERA5 reads sunny but the site measured < 100 W/m² cannot be scored (the source file is pre-filtered at Gt ≥ 100).

Sensitivity (ERA5 at neighbouring grid points, same geometry; Tier 2 MAE on held-out days):

| Grid point | ERA5 Gt MAE (W/m²) | r | Tier 2 MAE (W) |
|---|---|---|---|
| 28.50, 77.25 (chosen) | 137.9 | 0.790 | 21.88 |
| 28.25, 77.25 | 138.3 | 0.792 | 21.96 |
| 28.75, 77.25 | 137.5 | 0.789 | 21.68 |
| 28.00, 77.25 | 138.3 | 0.791 | 22.33 |
| 29.00, 77.25 | 138.4 | 0.783 | 21.90 |
| 28.50, 76.75 | 138.3 | 0.797 | 21.65 |
| 28.50, 77.75 | 139.4 | 0.782 | 22.18 |

Full discussion: `dayahead_extension.md`, section 7.
