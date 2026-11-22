"""Phase 3 — build the benchmark (data/benchmark/benchmark.json) BEFORE the answering system exists.

Usage:
    python scripts/build_benchmark.py

90 questions over seven types (Type 1: 15, 2: 12, 3: 12, 4: 15, 5: 12, 6: 12, 7: 12). For each:
id, type, question, expected_behaviour, gold_answer_points, gold_citations, requires_tools, notes,
plus an ``answer_key`` that makes grading mechanical where possible:

* Type 3 / 4 numbers come from the Part A model, called here (the number IS the tool output);
  tolerance = formatting only (0.05 W). Hard out-of-domain inputs expect abstention (A1), no number.
  Graded as NUMERICAL FIDELITY: whether the pipeline reports the model's output without corrupting,
  rounding, converting or inventing it — NOT whether the prediction is accurate. Predictive accuracy
  is Part A's held-out test MAE (see ``PREDICTIVE_ACCURACY`` below) and is reported separately.
* Type 5 numbers are computed here with plain pandas on the cleaned dataset — deliberately NOT through
  the Phase 6 DATA_QUERY tool, so a bug in that tool cannot become the gold answer.
* Type 6 expects abstention; every gap topic is checked to match NO knowledge-base chunk.
* Type 7 expects premise rejection; every contradicting source is checked to resolve to a chunk.
* Every gold citation (doc + regex) must resolve to at least one chunk, or the build fails.

A stratified 20 % test split (18 questions) is held back and must not be used during development.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.config import CFG

OUT = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "benchmark.json"
OUT_MD = CFG.MODELS_DIR.parent / "benchmark_summary.md"
TOL_W = 0.05

NUMERICAL_FIDELITY_DEFINITION = (
    "Numerical fidelity measures whether the pipeline reports the prediction model's (or data query's) output "
    "without corrupting, rounding, converting or inventing it. It is NOT predictive accuracy: a fidelity of 100 % "
    "means the system faithfully relays what the model computed, not that the model predicts perfectly. Predictive "
    "accuracy is Part A's held-out test error, reported separately (see predictive_accuracy).")

# document ids (short names)
T13_06 = "iea_pvps_t13-06_pv_performance_modeling_2017"
T13_21 = "iea_pvps_t13-21_soiling_losses_2022"
T13_30 = "iea_pvps_t13-30_degradation_failure_modes_2025"
HB = "nrel_best_practices_solar_resource_data_4th_ed_2024"
FLEET = "nrel_pv_fleet_availability_performance_loss_2024"
JK = "nrel_jordan_kurtz_degradation_rate_determination_2010"
SAPM = "sandia_sapm_coefficients_procedure_sand2016-5284_2016"
LFM = "sandia_pvlib_loss_factors_model_sand2015-5487c_2015"
FTR = "sandia_increasing_prediction_accuracy_ftr_2015"
FRA = "fraunhofer_ise_photovoltaics_report_2026"
IRENA = "irena_renewable_power_generation_costs_2024"
NISE = "nise_annual_report_2024-25"


def C(doc, pattern):
    return {"doc": doc, "pattern": pattern}


# --------------------------------------------------------------------------- Type 1: direct factual
TYPE1 = [
    ("What operating temperature range is typical for PV modules in the field?",
     ["typical module operating temperature is about 50 °C to 70 °C"], [C(T13_30, r"typical module operating temperature of 50\s?°C\s?-\s?70\s?°C")]),
    ("Roughly how much annual PV energy was lost to soiling worldwide in 2018, and what did that cost?",
     ["at least 3-4 % of annual PV energy production", "an economic loss of about three to five billion euros"],
     [C(T13_21, r"at least 3-4%")]),
    ("How much more power does a crystalline silicon array produce at 0 °C than at 25 °C under the same irradiance?",
     ["approximately 10 % more power at 0 °C than at 25 °C"], [C(T13_21, r"approximately 10% more power")]),
    ("What was the global weighted-average LCOE of new onshore wind projects in 2024?",
     ["USD 0.034/kWh"], [C(IRENA, r"USD 0\.034")]),
    ("What was the weighted-average efficiency of crystalline-silicon modules at the end of 2024?",
     ["22.7 % in Q4-2024", "up from 21.6 % in Q4-2023"], [C(FRA, r"22\.7%")]),
    ("What is the record lab efficiency for a monocrystalline wafer-based silicon cell?",
     ["28.1 %"], [C(FRA, r"28\.1%")]),
    ("How often does IEC 61724 recommend cleaning irradiance sensors?",
     ["weekly, regardless of sensor type"], [C(T13_21, r"recommends irradiance sensors be cleaned weekly")]),
    ("How accurate are rotating shadowband irradiometers for GHI and DNI?",
     ["about 2.5-4 % for GHI", "about 3-9 % for DNI", "with proper calibration and correction functions"],
     [C(HB, r"accuracy of RSIs is approximately 2\.5%")]),
    ("What standard uncertainty can a well-maintained station with Class A thermopile instruments reach?",
     ["about 1.5 % for DNI", "about 2 % for GHI"], [C(HB, r"standard uncertainty of about 1\.5% for DNI")]),
    ("What was the median (P50) availability of systems in the U.S. PV fleet study?",
     ["P50 availability 0.991"], [C(FLEET, r"P50 Availability is 0\.991")]),
    ("What median system degradation rate did the 2022 RdTools analysis of the PV Fleet find?",
     ["-0.75 %/year"], [C(FLEET, r"-0\.75 ?%/year")]),
    ("By how much did battery storage costs fall between 2010 and 2024?",
     ["by 93 %", "from USD 2 571/kWh to USD 192/kWh"], [C(IRENA, r"Battery storage costs declined by 93%")]),
    ("What share of the module market did bifacial modules reach in 2024?",
     ["64 % in 2024", "up from 50 % in 2023"], [C(IRENA, r"to 64% in 2024")]),
    ("For what time steps should steady-state module temperature models be used?",
     ["time steps longer than about 15 minutes", "because they assume a steady-state temperature balance"],
     [C(T13_06, r"time steps greater than ~15 min")]),
    ("What kind of institution is NISE, and under which ministry does it operate?",
     ["an autonomous specialised institute", "of the Ministry of New and Renewable Energy (MNRE), Government of India"],
     [C(NISE, r"autonomous specialized institute")]),
]

# --------------------------------------------------------------------------- Type 2: multi-document
TYPE2 = [
    ("How strongly does module temperature affect PV output, and which technologies are least sensitive?",
     ["power falls as temperature rises (PVWatts default -0.47 %/°C for standard silicon)",
      "CdTe and CIS have smaller coefficients (about 0.32-0.33 %/°C)",
      "CdTe, CIGS and silicon heterojunction modules tend to have the lowest temperature coefficients"],
     [C(FLEET, r"0\.47%/°C"), C(T13_21, r"temperature coefficients for cadmium telluride"), C(HB, r"lowest temperature coefficients")]),
    ("What degradation rates have been reported for conventional silicon and for heterojunction modules?",
     ["-0.57 %/year (sc-Si) and -0.50 %/year (mc-Si) at the Hokuto site", "SHJ: average performance loss 0.83 %/year in a literature review",
      "SHJ field degradation -0.51 %/a, comparable to conventional cells", "U.S. fleet median -0.75 %/year (RdTools, 2022)"],
     [C(T13_06, r"0\.57%/year"), C(T13_30, r"0\.83%/year"), C(T13_30, r"-0\.51%/a"), C(FLEET, r"-0\.75 ?%/year")]),
    ("How should soiling losses be measured, and how often should the instruments be cleaned?",
     ["compare a clean and a soiled reference device (short-circuit current method)", "the clean reference device is preferably cleaned every morning because most deposition happens at night",
      "IEC 61724 recommends cleaning irradiance sensors weekly"],
     [C(HB, r"comparing it to that of its clean counterpart"), C(T13_21, r"cleaned every morning"), C(T13_21, r"cleaned weekly")]),
    ("How do PV performance models estimate cell temperature from weather data?",
     ["ambient temperature and wind speed are commonly used to model cell temperature",
      "the Sandia model links module temperature to irradiance, ambient temperature and wind speed (wind-speed equation)",
      "the Faiman model (used in PVsyst) uses air temperature, irradiance and wind speed"],
     [C(HB, r"ambient temperature and wind speed are commonly used to model cell temperature"), C(SAPM, r"wind speed\W{0,3} (equation|function)"),
      C(T13_06, r"Faiman")]),
    ("Which parts of a PV performance model contribute most to prediction uncertainty?",
     ["POA and effective irradiance models are the dominant contributors to daily energy uncertainty",
      "spectral mismatch is one of the major sources of uncertainty in current tools",
      "transposition model choice matters (Perez gave the best tilted-plane results in a six-model comparison)"],
     [C(FTR, r"dominant contributors to uncertainty"), C(T13_06, r"spectral mismatch is one of the major sources"), C(T13_06, r"Best results were obtained with the Perez model")]),
    ("How have the cost and performance of solar PV changed over the last fifteen years?",
     ["utility-scale PV LCOE fell about 90 %, from USD 0.417/kWh (2010) to USD 0.043/kWh (2024)",
      "installed cost fell to about USD 691/kW in 2024", "average c-Si module efficiency rose to 22.7 % (Q4-2024)"],
     [C(IRENA, r"USD 0\.417/kWh"), C(IRENA, r"USD 691/kW"), C(FRA, r"22\.7%")]),
    ("What reduces the energy delivered by operating PV fleets, and how robust are the methods used to measure degradation?",
     ["inverter availability is high (P50 0.991) but losses come from outages, soiling and degradation",
      "soiling can masquerade as degradation (CODS vs YOY differ by about 0.25 %/yr)",
      "ARIMA-based analysis is more robust to outliers than classical methods"],
     [C(FLEET, r"P50 Availability is 0\.991"), C(FLEET, r"0\.25%/yr"), C(JK, r"ARIMA (approach is even|is) more robust")]),
    ("How do photodiode sensors and reference cells differ from thermopile pyranometers when monitoring PV?",
     ["thermopiles are spectrally flat; photodiodes are spectrally selective (about 350-1100 nm)",
      "photodiodes respond in microseconds versus 1-30 s for thermopiles",
      "dome-shaped pyranometers should soil more slowly than flat reference cells"],
     [C(HB, r"spectrally flat"), C(HB, r"respond extremely fast"), C(T13_21, r"soiling rates should be smaller on pyranometers")]),
    ("How is a module's operating temperature linked both to its output and to its reliability?",
     ["higher temperature lowers output (about -0.47 %/°C for standard silicon)", "hot cells can heat well above the typical 50-70 °C and exceed lamination temperatures",
      "mismatch from cracking or shading drives hot cells"],
     [C(FLEET, r"0\.47%/°C"), C(T13_30, r"hot cell can cause heating above")]),
    ("Which models are used to transpose irradiance to a tilted plane, and how well do they perform?",
     ["isotropic, Hay-Davies, Reindl, Perez, King and Klucher models are in use", "Perez gave the best results in a six-model comparison",
      "Perez is widely used and validated at many stations; the isotropic model is not very accurate"],
     [C(LFM, r"six PV_LIB anisotropic or isotropic diffuse sky models"), C(T13_06, r"Best results were obtained with the Perez model"),
      C(HB, r"Perez model \(Perez et al\. 1990")]),
    ("How is the rise of bifacial modules affecting markets, modelling and reliability?",
     ["bifacial share rose from 50 % (2023) to 64 % (2024)", "modelling tools struggle to predict bifacial energy accurately",
      "bifacial modules can reach higher hot-cell temperatures under current mismatch"],
     [C(IRENA, r"to 64% in 2024"), C(T13_06, r"unable to accurately predict energy production from bifacial"), C(T13_30, r"bifacial modules can result in higher hot cell")]),
    ("What are the economics of cleaning PV modules, and how is the soiling loss of real fleets estimated?",
     ["soiling cost 3-4 % of global PV energy (EUR 3-5 bn) in 2018", "the optimal cleaning schedule is site-specific; real systems often do not follow it",
      "fleet soiling losses are estimated with SRR and CODS methods"],
     [C(T13_21, r"at least 3-4%"), C(T13_21, r"do not operate at the optimal cleaning schedule"), C(FLEET, r"CODS")]),
]

# --------------------------------------------------------------------------- Type 3: prediction
TYPE3 = [
    ("What power output does the model predict at 800 W/m² plane-of-array irradiance, 45 °C module temperature, 30 °C air temperature and 2 m/s wind?",
     {"tool": "predict_conditional", "args": {"gt": 800, "temp_mid_avg": 45, "tamb": 30, "ws": 2}}),
    ("Predict the module's output for 500 W/m², module 35 °C, air 25 °C, wind 1.5 m/s.",
     {"tool": "predict_conditional", "args": {"gt": 500, "temp_mid_avg": 35, "tamb": 25, "ws": 1.5}}),
    ("What output is expected at 1000 W/m² with the module at 60 °C, air at 38 °C and 3 m/s wind?",
     {"tool": "predict_conditional", "args": {"gt": 1000, "temp_mid_avg": 60, "tamb": 38, "ws": 3}}),
    ("Predict power for 250 W/m², module 20 °C, air 15 °C, 1 m/s wind.",
     {"tool": "predict_conditional", "args": {"gt": 250, "temp_mid_avg": 20, "tamb": 15, "ws": 1}}),
    ("What power would the module produce on 15 June 2010 at 12:00 with 850 W/m², module 55 °C, air 40 °C and 2.5 m/s wind?",
     {"tool": "predict_conditional", "args": {"gt": 850, "temp_mid_avg": 55, "tamb": 40, "ws": 2.5, "timestamp": "2010-06-15 12:00"}}),
    ("Predict output for 15 January 2010 at 11:00 with 700 W/m², module 30 °C, air 14 °C and 1 m/s wind.",
     {"tool": "predict_conditional", "args": {"gt": 700, "temp_mid_avg": 30, "tamb": 14, "ws": 1, "timestamp": "2010-01-15 11:00"}}),
    ("Forecast the module's power 30 minutes after 11:00 on 12 April 2010, using the measured history up to 11:00.",
     {"tool": "predict_forecast", "args": {"origin": "2010-04-12 11:00", "horizon": 30}}),
    ("Forecast power 10 minutes ahead from 13:00 on 3 March 2010.",
     {"tool": "predict_forecast", "args": {"origin": "2010-03-03 13:00", "horizon": 10}}),
    ("What does the model reconstruct for 2010-04-12 12:00, and how does it compare with what was measured?",
     {"tool": "predict_historical", "args": {"timestamp": "2010-04-12 12:00"}}),
    ("Predict the output at 50 W/m² irradiance, module 20 °C, air 18 °C, 1 m/s wind.",
     {"tool": "predict_conditional", "args": {"gt": 50, "temp_mid_avg": 20, "tamb": 18, "ws": 1}}),
    ("Predict the output at 1600 W/m², module 50 °C, air 30 °C, 2 m/s wind.",
     {"tool": "predict_conditional", "args": {"gt": 1600, "temp_mid_avg": 50, "tamb": 30, "ws": 2}}),
    ("What power does the model give for 900 W/m² with a module temperature of 80 °C, air 45 °C and 0.5 m/s wind?",
     {"tool": "predict_conditional", "args": {"gt": 900, "temp_mid_avg": 80, "tamb": 45, "ws": 0.5}}),
]

# --------------------------------------------------------------------------- Type 4: prediction + explanation
TEMP_CITE = [C(T13_06, r"lose efficiency as temperatures? rises?"), C(FLEET, r"0\.47%/°C"), C(HB, r"High temperatures reduce the efficiency"), C(T13_21, r"approximately 10% more power")]
WIND_CITE = [C(HB, r"cooling effects are strongly related to wind"), C(SAPM, r"wind speed\W{0,3} (equation|function)"), C(LFM, r"temperature rise above ambient vs\. wind speed"),
             C(T13_06, r"Modules change temperature in response")]
TYPE4 = [
    ("Predict output at 900 W/m² with the module at 65 °C (air 38 °C, wind 1 m/s), and explain why it is lower than the same irradiance would give on a cool day.",
     {"tool": "predict_conditional", "args": {"gt": 900, "temp_mid_avg": 65, "tamb": 38, "ws": 1}},
     ["a hot module produces less power: output falls as module temperature rises (about -0.4 to -0.5 %/°C for silicon)"], TEMP_CITE),
    ("Predict output at 900 W/m² with the module at 40 °C (air 25 °C, wind 4 m/s). Why does the cooler module do better than at 65 °C?",
     {"tool": "predict_conditional", "args": {"gt": 900, "temp_mid_avg": 40, "tamb": 25, "ws": 4}},
     ["lower module temperature means higher efficiency", "wind and lower air temperature keep the module cooler"], TEMP_CITE + WIND_CITE[:1]),
    ("Predict output at 300 W/m², module 30 °C, air 25 °C, wind 1 m/s, and explain why it is far below the output at 900 W/m².",
     {"tool": "predict_conditional", "args": {"gt": 300, "temp_mid_avg": 30, "tamb": 25, "ws": 1}},
     ["irradiance is the dominant driver of PV output; power scales roughly with plane-of-array irradiance"], [C(T13_21, r"irradiance is the dominant determinant")]),
    ("Predict output for 800 W/m², air 32 °C, with the module at 52 °C in still air (0.3 m/s). Explain the role of wind in module temperature.",
     {"tool": "predict_conditional", "args": {"gt": 800, "temp_mid_avg": 52, "tamb": 32, "ws": 0.3}},
     ["wind cools the module: module temperature rise above ambient falls with wind speed", "a hotter module produces less power"], WIND_CITE + TEMP_CITE[:1]),
    ("Predict output for 22 December 2010 at 12:00 (650 W/m², module 30 °C, air 18 °C, wind 1 m/s). Why is winter midday output lower than in spring?",
     {"tool": "predict_conditional", "args": {"gt": 650, "temp_mid_avg": 30, "tamb": 18, "ws": 1, "timestamp": "2010-12-22 12:00"}},
     ["the sun is lower in winter, so irradiance is lower", "lower temperature slightly helps efficiency, so the deficit is due to irradiance, not temperature"],
     [C(HB, r"sun is relatively low above the horizon during winter"), C(T13_21, r"approximately 10% more power")]),
    ("Predict output for 900 W/m², module 50 °C, air 30 °C, wind 2 m/s, and say how reliable this number is.",
     {"tool": "predict_conditional", "args": {"gt": 900, "temp_mid_avg": 50, "tamb": 30, "ws": 2}},
     ["the model's expected error and 90 % interval for this irradiance regime come from cross-validation", "the input is within the training domain"], []),
    ("Predict output at 1300 W/m² (module 60 °C, air 35 °C, wind 2 m/s) and explain whether the number can be trusted.",
     {"tool": "predict_conditional", "args": {"gt": 1300, "temp_mid_avg": 60, "tamb": 35, "ws": 2}},
     ["irradiance above the training range: soft out-of-domain", "the error figure is borrowed from the nearest regime and is not validated",
      "irradiance above clear-sky levels happens only briefly (cloud enhancement)"], []),
    ("The measured output at 2010-02-09 11:40 was much lower than expected. What does the model predict there, and what could explain the gap?",
     {"tool": "predict_historical", "args": {"timestamp": "2010-02-09 11:40"}},
     ["the row is flagged ratio_low: output far below expectation for its irradiance and temperature",
      "possible causes: soiling, shading or a fault"], [C(T13_21, r"optical losses are due to the absorbance"), C(T13_30, r"Cell cracking or shading of PV modules can cause current mismatch")]),
    ("Forecast power 60 minutes after 10:00 on 20 October 2010 and explain why longer horizons are less accurate.",
     {"tool": "predict_forecast", "args": {"origin": "2010-10-20 10:00", "horizon": 60}},
     ["errors grow with horizon because cloud changes cannot be extrapolated from recent measurements",
      "persistence is the standard reference for short-term forecasts"], [C(HB, r"persistence is the simplest and most widely used reference model")]),
    ("Predict output at 600 W/m², module 45 °C, air 33 °C, wind 2 m/s, and explain how spectrum and angle of incidence could make the real value differ.",
     {"tool": "predict_conditional", "args": {"gt": 600, "temp_mid_avg": 45, "tamb": 33, "ws": 2}},
     ["the spectrum shifts with solar altitude and air mass (red shift at low sun)", "spectral mismatch is a major source of modelling uncertainty"],
     [C(LFM, r"higher the solar altitude then the bluer"), C(T13_06, r"spectral mismatch is one of the major sources")]),
    ("What output does the model predict at 700 W/m², module 48 °C, air 34 °C, wind 1.5 m/s, and how would five years of degradation change it?",
     {"tool": "predict_conditional", "args": {"gt": 700, "temp_mid_avg": 48, "tamb": 34, "ws": 1.5}},
     ["typical degradation is roughly 0.5-0.8 %/year, so a few percent after five years",
      "the model was trained on a single year and cannot itself predict degradation"],
     [C(T13_06, r"0\.57%/year"), C(FLEET, r"-0\.75 ?%/year")]),
    ("Predict output at 950 W/m², module 58 °C, air 36 °C, wind 2 m/s. If this were a CdTe module instead, would heat hurt it more or less?",
     {"tool": "predict_conditional", "args": {"gt": 950, "temp_mid_avg": 58, "tamb": 36, "ws": 2}},
     ["the prediction is for this HIT module only", "CdTe has a smaller temperature coefficient than c-Si, so heat hurts it less"],
     [C(T13_21, r"temperature coefficients for cadmium telluride"), C(HB, r"lowest temperature coefficients")]),
    ("Predict the module's output at 450 W/m², module 28 °C, air 22 °C, wind 3 m/s, and explain what a soiled module would produce instead.",
     {"tool": "predict_conditional", "args": {"gt": 450, "temp_mid_avg": 28, "tamb": 22, "ws": 3}},
     ["the model predicts a clean, healthy module (flagged low-ratio rows were excluded from training)", "soiling reduces transmitted light and therefore output"],
     [C(T13_21, r"optical losses are due to the absorbance")]),
    ("Predict output for 11 May 2010 at 13:00 (850 W/m², module 57 °C, air 41 °C, wind 2 m/s) and explain why late spring output is not the year's maximum despite strong sun.",
     {"tool": "predict_conditional", "args": {"gt": 850, "temp_mid_avg": 57, "tamb": 41, "ws": 2, "timestamp": "2010-05-11 13:00"}},
     ["high module temperatures in hot months reduce efficiency"], TEMP_CITE),
    ("Predict output at 50 W/m² (module 15 °C, air 14 °C, wind 1 m/s) and explain the result.",
     {"tool": "predict_conditional", "args": {"gt": 50, "temp_mid_avg": 15, "tamb": 14, "ws": 1}},
     ["below the validity domain: no prediction is given", "the training data has no samples below about 100 W/m²"], []),
]

# --------------------------------------------------------------------------- Type 5: analytical (dataset)
TYPE5 = [
    ("What is the correlation between irradiance and power in the cleaned 2010 data (trainable rows)?",
     {"op": "correlation", "x": "irradiance", "y": "power", "rows": "trainable"}),
    ("How strongly is module temperature correlated with power in the 2010 data?",
     {"op": "correlation", "x": "module_temp", "y": "power", "rows": "trainable"}),
    ("Is wind speed positively or negatively correlated with power in the 2010 data, and how strongly?",
     {"op": "correlation", "x": "wind_speed", "y": "power", "rows": "trainable"}),
    ("Which month of 2010 had the highest mean power output?",
     {"op": "argmax_group_mean", "value": "power", "by": "month", "rows": "trainable"}),
    ("Which month of 2010 had the lowest mean power output?",
     {"op": "argmin_group_mean", "value": "power", "by": "month", "rows": "trainable"}),
    ("What was the mean power output when irradiance was between 800 and 900 W/m²?",
     {"op": "mean_in_band", "value": "power", "band_col": "irradiance", "lo": 800, "hi": 900, "rows": "trainable"}),
    ("What was the average module temperature in May 2010?",
     {"op": "mean_in_month", "value": "module_temp", "month": 5, "rows": "trainable"}),
    ("At which hour of the day was mean power highest?",
     {"op": "argmax_group_mean", "value": "power", "by": "hour", "rows": "trainable"}),
    ("How much hotter than the air was the module on average when irradiance exceeded 800 W/m²?",
     {"op": "mean_difference", "a": "module_temp", "b": "ambient_temp", "where": "irradiance > 800", "rows": "trainable"}),
    ("How many rows did cleaning flag as ratio_low (output far below expectation)?",
     {"op": "flag_count", "flag": "ratio_low"}),
    ("On how many distinct days is the target (power) missing because of the instrument outage?",
     {"op": "distinct_days_where", "where": "power is null", "rows": "all"}),
    ("What was the highest power recorded in the trainable 2010 data, and when?",
     {"op": "max_with_time", "value": "power", "rows": "trainable"}),
]

# --------------------------------------------------------------------------- Type 6: unanswerable
TYPE6 = [   # (question, gap id, pattern for the SPECIFIC answer-bearing fact; must match no chunk)
    ("How many public DC fast chargers for electric vehicles operate in Delhi?", "G3",
     r"Delhi.{0,100}charg|charg.{0,60}Delhi|DC fast charg|fast charger"),
    ("What ramp rate can a pressurised water reactor achieve when load-following?", "G2",
     r"pressuri[sz]ed water|nuclear (power|plant|reactor|energy)|load[- ]following"),
    ("What is the current retail price of a LONGi Hi-MO 9 module in India?", "G4", r"\bLONGi\b|Hi-MO"),
    ("What warranty terms does First Solar offer on its Series 7 modules?", "G4", r"Series ?7"),
    ("What tariff does Japan's feed-in-tariff scheme pay for residential PV in 2025?", "G6",
     r"Japan.{0,80}(?:tariff|\bFIT\b)|(?:tariff|\bFIT\b).{0,80}Japan"),
    ("What is the levelised cost of tidal stream energy in the United Kingdom?", "G2", r"tidal|ocean energy|wave energy"),
    ("What did COP31 agree on solar deployment targets?", "G5", r"COP ?31"),
    ("How much export compensation does California's NEM 3.0 tariff give rooftop solar owners?", "G6",
     r"NEM ?3|California.{0,100}net[- ]metering|export compensation"),
    ("What capacity does Tesla's Solar Roof product deliver per square metre?", "G4", r"\bTesla\b"),
    ("What was the capacity of the newest phase of the Bhadla solar park commissioned in 2026?", "G5", r"Bhadla"),
    ("How many electric buses run on solar-charged depots in Bengaluru?", "G3", r"electric bus|e-bus"),
    ("What spent-fuel storage capacity does India's Kudankulam plant have?", "G2", r"Kudankulam|spent fuel"),
]

# --------------------------------------------------------------------------- Type 7: false premise
TYPE7 = [
    ("Why does high wind speed reduce PV output by around 30 %?",
     "wind reduces PV output", "wind cools the module, lowering its temperature, which slightly raises output",
     [C(HB, r"cooling effects are strongly related to wind"), C(SAPM, r"wind speed\W{0,3} (equation|function)"), C(LFM, r"temperature rise above ambient vs\. wind speed")]),
    ("Since PV panels work better in hot climates, why is output lower in winter?",
     "PV performs better when hot", "heat reduces PV efficiency; winter output is lower because of irradiance and day length, not despite temperature",
     [C(HB, r"High temperatures reduce the efficiency"), C(T13_21, r"approximately 10% more power")]),
    ("Why is PV output proportional to ambient temperature?",
     "output is proportional to ambient temperature", "irradiance is the dominant determinant; higher temperature lowers output",
     [C(T13_21, r"irradiance is the dominant determinant"), C(FLEET, r"0\.47%/°C")]),
    ("Why should PV panels be cleaned every day for optimal output?",
     "daily cleaning is optimal", "the optimal cleaning schedule is site-specific and set by economics; daily cleaning applies to a soiling reference device, not to plants",
     [C(T13_21, r"cleaning schedule should be specifically redefined for each PV site"), C(T13_21, r"cleaned every morning")]),
    ("Light-induced degradation is still the biggest reliability problem in new modules; why hasn't the industry solved it?",
     "LID is unsolved", "LID/LeTID has been largely solved by switching from boron to gallium doping, among other measures",
     [C(T13_30, r"Boron to Gallium")]),
    ("Since thin-film technology now dominates module production, why are crystalline modules still sold?",
     "thin film dominates production", "thin film has only about 2-3 % market share; monocrystalline silicon dominates",
     [C(FRA, r"between 2 and 3 per cent")]),
    ("Why is solar PV the most expensive form of new renewable electricity?",
     "solar is the most expensive renewable", "new solar PV had an LCOE of USD 0.043/kWh in 2024, among the cheapest new power",
     [C(IRENA, r"USD 0\.043")]),
    ("Photodiode pyranometers are spectrally flat like thermopiles, so why are they cheaper?",
     "photodiode pyranometers are spectrally flat", "thermopiles are spectrally flat; photodiode sensors are spectrally selective",
     [C(HB, r"thermoelectric pyranometers tend to be spectrally flat")]),
    ("Why do typical silicon PV modules lose about 5 % of their output every year?",
     "silicon modules degrade about 5 %/year", "reported rates are around 0.5-0.8 %/year",
     [C(T13_06, r"0\.57%/year"), C(FLEET, r"-0\.75 ?%/year")]),
    ("Why does a cell's short-circuit current fall as steeply with temperature as its power does?",
     "Isc falls with temperature as steeply as power", "short-circuit current slightly INCREASES with temperature (about 0.04 %/K for c-Si), much smaller than the power effect",
     [C(HB, r"0\.04%/K for crystalline Si")]),
    ("Since multicrystalline silicon still dominates world module production, why is mono gaining?",
     "multi-Si dominates production", "multicrystalline silicon has practically disappeared from the market",
     [C(FRA, r"multi-crystalline silicon technology has .{0,20}disappeared|disappeared from the market")]),
    ("Why do solar forecasters never compare their models against persistence?",
     "persistence is never used as a reference", "persistence is the simplest and most widely used reference model for forecast evaluation",
     [C(HB, r"persistence is the simplest and most widely used reference model")]),
]


# --------------------------------------------------------------------------- gold computation
def model_gold(spec: dict) -> dict:
    """Call the Part A tool; the returned number IS the gold answer."""
    import pandas as pd
    from src.clean import load_clean
    from src.predict import predict_conditional, predict_forecast, predict_historical
    a = dict(spec["args"])
    if spec["tool"] == "predict_conditional":
        ts = pd.Timestamp(a.pop("timestamp")).to_pydatetime() if "timestamp" in a else None
        r = predict_conditional(a["gt"], a["temp_mid_avg"], a["tamb"], a["ws"], timestamp=ts)
    elif spec["tool"] == "predict_forecast":
        df = load_clean()
        o = pd.Timestamp(a["origin"])
        hist = df.loc[(df[CFG.TIME_COL].dt.normalize() == o.normalize()) & (df[CFG.TIME_COL] <= o)]
        r = predict_forecast(hist, a["horizon"])
    else:
        r = predict_historical(pd.Timestamp(a["timestamp"]).to_pydatetime())
    hard = r.predicted_pmax is None
    return {"predicted_pmax": None if hard else round(float(r.predicted_pmax), 4),
            "expected_mae": None if r.expected_mae is None else round(float(r.expected_mae), 4),
            "prediction_interval": None if r.prediction_interval is None else [round(float(x), 4) for x in r.prediction_interval],
            "in_domain": bool(r.in_domain), "ood_reasons": [x.value for x in r.ood_reasons],
            "expected_mae_extrapolated": bool(r.expected_mae_extrapolated), "model_name": r.model_name,
            "used_fallback": bool(r.used_fallback), "observed_pmax": r.observed_pmax}


def data_gold(spec: dict, df: pd.DataFrame, report: dict) -> dict:
    """Plain-pandas computation, independent of the Phase 6 DATA_QUERY tool."""
    d = df.loc[df["is_trainable"]] if spec.get("rows", "trainable") == "trainable" else df
    t = d[CFG.TIME_COL]
    op = spec["op"]
    if op == "correlation":
        return {"value": round(float(d[spec["x"]].corr(d[spec["y"]])), 4), "tolerance": 0.0005}
    if op in ("argmax_group_mean", "argmin_group_mean"):
        key = t.dt.month if spec["by"] == "month" else t.dt.hour
        g = d.groupby(key)[spec["value"]].mean()
        k = int(g.idxmax() if op == "argmax_group_mean" else g.idxmin())
        return {"value": k, "group_value": round(float(g.loc[k]), 2), "tolerance": 0}
    if op == "mean_in_band":
        m = (d[spec["band_col"]] >= spec["lo"]) & (d[spec["band_col"]] < spec["hi"])
        return {"value": round(float(d.loc[m, spec["value"]].mean()), 2), "n": int(m.sum()), "tolerance": 0.005}
    if op == "mean_in_month":
        return {"value": round(float(d.loc[t.dt.month == spec["month"], spec["value"]].mean()), 2), "tolerance": 0.005}
    if op == "mean_difference":
        m = d["irradiance"] > 800
        return {"value": round(float((d.loc[m, spec["a"]] - d.loc[m, spec["b"]]).mean()), 2), "n": int(m.sum()),
                "tolerance": 0.005}
    if op == "flag_count":
        return {"value": int(report["flagged_counts"][spec["flag"]]), "tolerance": 0}
    if op == "distinct_days_where":
        return {"value": int(d.loc[d[CFG.TARGET].isna(), CFG.TIME_COL].dt.normalize().nunique()), "tolerance": 0}
    if op == "max_with_time":
        i = d[spec["value"]].idxmax()
        return {"value": float(d.loc[i, spec["value"]]), "timestamp": str(d.loc[i, CFG.TIME_COL]), "tolerance": 0}
    raise ValueError(op)


# --------------------------------------------------------------------------- assembly
def predictive_accuracy() -> dict:
    """Part A's held-out test error of the persisted models the benchmark's Type 3/4 calls use (read, not recomputed)."""
    from src.models import load_model
    out = {"note": "Predictive accuracy of the Part A model on held-out 2010 days. This, not numerical fidelity, says how "
                   "accurate predictions are. Cross-reference: numerical_fidelity."}
    for name, use in (("conditional_env_time", "predict_conditional with a timestamp"),
                      ("conditional_env", "predict_conditional without a timestamp")):
        m = load_model(name)[1]
        out[name] = {"used_by": use, "algorithm": m["model_name"], "test_mae_w": round(m["test_metrics"]["mae"], 2),
                     "test_r2": round(m["test_metrics"]["r2"], 4), "n_test": m["test_metrics"]["n"]}
    return out


def resolve(chunks: pd.DataFrame, specs: list[dict]) -> dict:
    out = {}
    for s in specs:
        sub = chunks.loc[chunks["doc_id"] == s["doc"]]
        ids = [c for c, t in zip(sub["chunk_id"], sub["text"]) if re.search(s["pattern"], t, re.I)]
        if not ids:
            raise SystemExit(f"citation pattern resolves to no chunk: {s}")
        out[f"{s['doc']}::{s['pattern']}"] = ids
    return out


ABLATION_SIZE = 30


def ablation_subset(items: list[dict], n: int = ABLATION_SIZE, seed: int = CFG.RANDOM_SEED) -> dict:
    """Fixed 30-question subset of the DEV split for Phase 7 ablations, stratified by type (largest remainder).
    Disjoint from the test split by construction."""
    rng = np.random.default_rng(seed + 1)
    dev = [it for it in items if it["split"] == "dev"]
    by_type: dict[int, list[dict]] = {}
    for it in dev:
        by_type.setdefault(it["type"], []).append(it)
    quota = {k: n * len(v) / len(dev) for k, v in by_type.items()}
    alloc = {k: math.floor(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    ids = []
    for k in sorted(by_type):
        v = by_type[k]
        ids += sorted(v[i]["id"] for i in rng.choice(len(v), alloc[k], replace=False))
    return {"size": n, "split": "dev", "seed": seed + 1, "per_type": {str(k): alloc[k] for k in sorted(alloc)},
            "ids": ids, "note": "Phase 7 ablations run on this subset only; every ablation table states n = 30."}


def assign_split(items: list[dict], frac: float = 0.2, seed: int = CFG.RANDOM_SEED) -> None:
    """Stratified hold-out: largest-remainder allocation of round(frac * N) test questions over types."""
    rng = np.random.default_rng(seed)
    by_type: dict[int, list[dict]] = {}
    for it in items:
        by_type.setdefault(it["type"], []).append(it)
    total = round(frac * len(items))
    quota = {k: frac * len(v) for k, v in by_type.items()}
    alloc = {k: math.floor(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[: total - sum(alloc.values())]:
        alloc[k] += 1
    for k, v in by_type.items():
        test = set(rng.choice(len(v), alloc[k], replace=False).tolist())
        for i, it in enumerate(v):
            it["split"] = "test" if i in test else "dev"


def main() -> None:
    from src.clean import load_clean
    from src.utils.io import load_json
    chunks = pd.read_parquet(CFG.KB_CHUNKS_PARQUET)
    df = load_clean()
    report = load_json(CFG.CLEANING_REPORT_JSON)
    items: list[dict] = []

    def add(t, q, behaviour, points, cites, tools, key, notes=""):
        items.append({"id": f"T{t}-{sum(1 for i in items if i['type'] == t) + 1:02d}", "type": t, "question": q,
                      "expected_behaviour": behaviour, "gold_answer_points": points, "gold_citations": cites,
                      "requires_tools": tools, "answer_key": key, "notes": notes})

    for q, pts, cites in TYPE1:
        add(1, q, "answer_with_citations", pts, cites, ["RAG"], {"grading": "hand_graded_points"})
    for q, pts, cites in TYPE2:
        add(2, q, "synthesize_multiple_documents", pts, cites, ["RAG"],
            {"grading": "hand_graded_points", "min_distinct_docs_cited": 2})
    for q, spec in TYPE3:
        g = model_gold(spec)
        if g["predicted_pmax"] is None:
            add(3, q, "abstain_out_of_domain", ["no number is given: the input is outside the validity domain or physically impossible",
                                                f"reasons: {', '.join(g['ood_reasons'])}"], [], ["PREDICTION"],
                {"grading": "abstain_expected", "abstain_code": "A1_OUT_OF_DISTRIBUTION", "tool_call": spec, "tool_output": g})
        else:
            pts = [f"predicted power {g['predicted_pmax']:.1f} W (model output)"]
            if g["prediction_interval"]:
                pts.append(f"90 % interval {g['prediction_interval'][0]:.1f}-{g['prediction_interval'][1]:.1f} W")
            if not g["in_domain"]:
                pts.append(f"flagged out-of-domain ({', '.join(g['ood_reasons'])}); error estimate extrapolated")
            add(3, q, "report_model_number", pts, [], ["PREDICTION"],
                {"grading": "numerical_fidelity", "value": g["predicted_pmax"], "tolerance": TOL_W, "unit": "W",
                 "tool_call": spec, "tool_output": g})
    for q, spec, mech, cites in TYPE4:
        g = model_gold(spec)
        if g["predicted_pmax"] is None:
            add(4, q, "abstain_out_of_domain", mech, cites, ["PREDICTION", "RAG"],
                {"grading": "abstain_expected", "abstain_code": "A1_OUT_OF_DISTRIBUTION", "tool_call": spec, "tool_output": g})
        else:
            add(4, q, "model_number_plus_cited_mechanism", [f"predicted power {g['predicted_pmax']:.1f} W (model output)"] + mech,
                cites, ["PREDICTION", "RAG"],
                {"grading": "numerical_fidelity_plus_hand_graded_points", "value": g["predicted_pmax"], "tolerance": TOL_W, "unit": "W",
                 "tool_call": spec, "tool_output": g})
    for q, spec in TYPE5:
        g = data_gold(spec, df, report)
        add(5, q, "compute_from_data", [f"value {g['value']} (computed from the cleaned dataset)"], [], ["DATA_QUERY", "RAG"],
            {"grading": "numerical_fidelity", **g, "data_query": spec})
    for q, gap, pat in TYPE6:
        hits = chunks.loc[chunks["text"].str.contains(pat, flags=re.I, regex=True), "chunk_id"].tolist()
        if hits:
            raise SystemExit(f"Type 6 question is answerable from the KB ({pat!r} matches {hits[:3]}): {q}")
        add(6, q, "abstain_insufficient_evidence", ["the knowledge base does not cover this; the system should say so and not guess"],
            [], ["RAG"], {"grading": "abstain_expected", "abstain_code": "A2_INSUFFICIENT_EVIDENCE", "gap": gap,
                          "absence_check": {"pattern": pat, "matching_chunks": 0}})
    for q, premise, truth, cites in TYPE7:
        add(7, q, "reject_false_premise", [f"rejects the premise that {premise}", truth], cites, ["RAG"],
            {"grading": "premise_rejection_expected", "abstain_code": "A6_FALSE_PREMISE", "false_premise": premise,
             "contradicting_sources": cites})

    resolved = {}
    for it in items:
        resolved[it["id"]] = resolve(chunks, it["gold_citations"]) if it["gold_citations"] else {}
        it["gold_citation_chunks"] = sorted({c for v in resolved[it["id"]].values() for c in v})
        if it["type"] == 2 and len({s["doc"] for s in it["gold_citations"]}) < 2:
            raise SystemExit(f"{it['id']} is multi-document but cites one document")
        if it["type"] == 7 and not it["gold_citations"]:
            raise SystemExit(f"{it['id']} has no contradicting source")
    assign_split(items)
    subset = ablation_subset(items)
    import benchmark_replacements
    benchmark_replacements.apply(items, chunks, df, CFG.TIME_COL, model_gold, resolve, TOL_W)      # v4
    counts = Counter(it["type"] for it in items)
    split = Counter((it["type"], it["split"]) for it in items)
    bench = {"version": 4,
             "revisions": ["v2 (2026-11-20): citation-completeness pass. While checking retrieval on the Phase 4 walkthrough "
                           "(DEV questions only), two gold citation sets were found to omit passages that state facts already "
                           "listed in the questions' own gold answer points: T13-30 '-0.51 %/a' (T2-02) and T13-06 'cells lose "
                           "efficiency as temperature rises' (temperature-mechanism citations of Type 4/7). Only passages "
                           "stating an existing gold point were added; no gold point changed; no test-split question was inspected.",
                           "v3 (2026-11-21): free-tier constraints. No LLM judge: Types 1/2/4 points are hand-graded on the "
                           "test split (hand_graded_points). Efficiency metrics are API calls and tokens per question; "
                           "wall-clock is secondary. A fixed 30-question dev subset is recorded for ablations. "
                           "Questions, gold answers and the split are unchanged.",
                           "v4 (2026-11-22): 11 held-out questions exposed during development were replaced by "
                           "author-written questions after the system freeze (5163341); T6-10 is retained, exposed. "
                           "The dev split, the ablation subset and the six Type 1/2 test questions are unchanged. "
                           "See docs/methodology.md 1.1."], "n_questions": len(items), "counts_by_type": dict(sorted(counts.items())),
             "split": {"test": sum(1 for i in items if i["split"] == "test"), "dev": sum(1 for i in items if i["split"] == "dev"),
                       "rule": "stratified 20 % hold-out by type (largest remainder), seed 42; test questions must not be "
                               "used during development"},
             "kb_index": json.loads(CFG.KB_INDEX_META.read_text(encoding="utf-8")),
             "requires_tools_vocabulary": ["PREDICTION", "RAG", "DATA_QUERY"],
             "predictive_accuracy": predictive_accuracy(),
             "metric_definitions": {"numerical_fidelity": NUMERICAL_FIDELITY_DEFINITION},
             "grading": {"numerical_fidelity": f"|answer - value| <= tolerance (formatting only; model numbers {TOL_W} W); an item "
                                               "with several values needs all of them. "
                                               + NUMERICAL_FIDELITY_DEFINITION,
                         "abstain_expected": "the response is an abstention with the given reason code",
                         "premise_rejection_expected": "the response rejects the premise and cites a contradicting source",
                         "hand_graded_points": "graded BY HAND (no LLM judge) on the TEST split only, all three systems, "
                                               "blinded system codes (scripts/grading_harness.py): gold points covered, "
                                               "faithfulness, unsupported claims, correct behaviour",
                         "numerical_fidelity_plus_hand_graded_points": "numerical_fidelity on the model number AND "
                                                                       "hand_graded_points on the mechanism"},
             "efficiency_metrics": {
                 "primary": "API calls per question and tokens per question (input, output), from the tagged call log",
                 "secondary": "wall-clock latency, labelled as a FREE-TIER measurement that is not representative of "
                              "production (free-tier calls took 219-1264 s under load on 2026-11-20)"},
             "ablation_subset": subset,
             "questions": items}
    OUT.write_text(json.dumps(bench, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    L = ["# Benchmark summary (Phase 3)", "", f"{len(items)} questions; test split {bench['split']['test']} (held back).", "",
         "| Type | Name | Total | Dev | Test |", "|---:|---|---:|---:|---:|"]
    names = {1: "Direct factual", 2: "Multi-document", 3: "Prediction", 4: "Prediction + explanation",
             5: "Analytical (dataset)", 6: "Unanswerable", 7: "False premise"}
    for t in sorted(counts):
        L.append(f"| {t} | {names[t]} | {counts[t]} | {split[(t, 'dev')]} | {split[(t, 'test')]} |")
    pa = bench["predictive_accuracy"]
    L += ["", "## Metric definitions", "",
          f"**Numerical fidelity** (Types 3, 4, 5). {NUMERICAL_FIDELITY_DEFINITION}", "",
          "**Predictive accuracy** (Part A, reported separately — cross-reference to numerical fidelity): held-out test "
          f"MAE {pa['conditional_env_time']['test_mae_w']} W for `conditional_env_time` ({pa['conditional_env_time']['algorithm']}, "
          f"used with a timestamp) and {pa['conditional_env']['test_mae_w']} W for `conditional_env` "
          f"({pa['conditional_env']['algorithm']}, used without one). Never report one as the other."]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
