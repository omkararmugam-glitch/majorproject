# SYNTHETIC_ambiguous_test.xlsx: every ANSWER_KEY defect, and what the pipeline did with it

Status: **ok**. 1 repair applied, 12 rows quarantined at intake, 145 rows trainable.

| # | defect (ANSWER_KEY) | count in file | found | outcome | evidence |
|---|---|---|---|---|---|
| 0 | Column names differ from the 2010 file |  | 6 | repaired (mapped) | mapping by physics score: timestamp=Date_Time, power=P_max_W, irradiance=GHI_Wm2, module_temp=Module_Temp_C, ambient_temp=Ambient_Temp_C, wind_speed=Wind_Speed_ms |
| 1 | Numeric sentinel -999 read as a real number | 14 | 14 | repaired (to null) | numeric sentinel, nulled before any statistic |
| 2 | Numeric sentinel 9999 read as a real number | 9 | 9 | repaired (to null) | numeric sentinel, nulled before any statistic |
| 3 | Numeric sentinel -9999 read as a real number | 7 | 7 | repaired (to null) | numeric sentinel, nulled before any statistic |
| 4 | Text sentinel 'missing' (survives pandas default na_values) | 5 | 5 | repaired (to null) | text sentinel 'missing', nulled |
| 5 | Non-coercible text in a numeric column | 3 | 3 | repaired (to null) | 0 coerced to numbers, 3 nulled (P_max_W: 0 coerced, 3 nulled) |
| 6 | Scattered nulls, single column | 23 | 22 | reported; gap-filled where one step, else left null | 23 in the file, 1 of them on a trailing row quarantined for having no power: P_max_W: 8 (power is never imputed); GHI_Wm2: 13 (13 gap-filled, marked imputed); Module_Temp_C: 9 (7 gap-filled, marked imputed); Ambient_Temp_C: 6 (6 gap-filled, marked imputed); Wi |
| 7 | All five electrical columns null simultaneously | 5 | 5 | quarantined (null target); co-null group found for 3 of the 5 columns | co-null group ['I_mp_A', 'V_oc_V', 'I_sc_A'] on 5 rows: P_max_W and V_mp_V also carry nulls of their own (text 'error' / 'missing'), so their null pattern is not identical and they are not grouped; the 5 rows have no P_max_W and are flagged null_target (8 rows |
| 8 | Trailing nulls in the target | 9 | 9 | quarantined (truncated) | 0 rows from the start and 9 from the end have no P_max_W: truncated to quarantine |
| 9 | Column entirely empty | 342 | 342 | repaired (column dropped) | dropped, not imputed: Notes |
| 10 | Negative irradiance | 1 | 1 | quarantined | below the radiometer offset (-4 W/m²): flagged, out of training; not clamped (only -4..0 is clamped) |
| 11 | Irradiance above any plausible ceiling | 1 | 1 | quarantined | above extraterrestrial + allowance at its date |
| 12 | Negative power | 1 | 1 | quarantined | negative power: physics-bound flag, out of training; sign-flip repair: n/a (not under sun, so not a flip candidate) |
| 13 | Module temperature far out of range | 1 | 1 | quarantined | module temperature outside physics bounds: flagged, not clamped |
| 14 | Mixed units in one column (Celsius and Fahrenheit) | 24 | 24 | repaired | Ambient_Temp_C — 24 values on 2012-03-12 were on a °F scale. Converted to °C. Repaired values fall within 0.9 σ of the same hours on 2012-03-11, 2012-03-13; before conversion they sat 54.3 σ away (pass ≤ 2.10 σ). |
| 15 | Duplicate timestamps, values agreeing | 2 | 2 | repaired (deduped) | deduped keeping the first; 2 agreed exactly, 1 disagreed |
| 16 | Duplicate timestamp, values DISAGREEING | 1 | 1 | quarantined (deduped, disagreement reported) | the later row is kept in the quarantine with its reason |
| 17 | Irregular sampling interval | 3 | 3 | reported (not resampled) | dominant 60 min; distribution 60 min: 323, 15 min: 3, 45 min: 3; not resampled |
| 18 | Timestamps unsorted | all rows | 173 | repaired (sorted) | sorted by timestamp |
| 19 | Constant / zero-variance column | 1 | 1 | repaired (dropped from features) | constant, carries no information: Array_ID |
| 20 | Near-duplicate of the target |  | 1 | quarantined (excluded as leakage) | rule 1 (correlation), rule 5 (near-copy of the target) |
| 21 | Night rows present | 157 | 178 | quarantined (excluded from training and metrics) | night rows by the daylight ladder (178 rows; the key counts hours 00-05 and 19-23) |

## Constructed unrepairable case

P_max_W divided by 1000 on odd days (W and kW on alternate days): **refused**.

> Mixed units in one column: column 'P_max_W' / 'GHI_Wm2': 67 sunlit rows on 8 days sit about 10^3.0 from the rest (6 days): the two scales are held by near-equal shares, so neither is a reference for the other and no conversion can be tested — each share is consistent with itself. Every candidate conversion was set aside for want of a reference. Fix: export one unit throughout and upload again
