# Hand check of newly verified claims (dev)

Read on 2026-11-22 by the AI assistant that wrote the fixes, against the full cited passages. Not an
independent review: the last column is left for the author's own check. Fix = the change that first
verified the claim (window = 1-3 sentence windows; joint = first joint-premise version).

| # | question | fix | claim | cited | judgement | note | author check |
|---:|---|---|---|---|---|---|---|
| 1 | T1-03 | window | A crystalline silicon array operating at an average temperature of 0°C will generate approximately 10% more power than an array operating at 25°C, for equal solar irradiance. | D1 | supported |  | |
| 2 | T1-03 | window | For example, a crystalline silicon array operating at an average temperature of 0°C will generate approximately 10% more power than an array operating at 25°C, for equal solar irradiance. | D1 | supported |  | |
| 3 | T1-04 | window | Between 2010 and 2024, the global weighted average LCOE of onshore wind fell 70%, from USD 0.113/kWh to USD 0.034/kWh. | D3 | supported |  | |
| 4 | T1-04 | window | Between 2010 and 2024, the global weighted average LCOE of onshore wind fell from USD 0.113/kWh to USD 0.034/kWh. | D3 | supported |  | |
| 5 | T1-05 | window | Total weighted average efficiency of crystalline Silicon (c-Si) wafer-based modules is 22.7% in Q4-2024. | D1 | supported |  | |
| 6 | T1-06 | window | The record lab cell efficiency is 28.1% for monocrystalline wafer-based technology. | D1 | supported |  | |
| 7 | T1-12 | window | Between 2010 and 2024, the costs of battery storage projects declined 93%, falling from USD 2 571/kWh to USD 192/kWh. | D1 | supported |  | |
| 8 | T1-12 | window | Between 2010 and 2024, the costs of battery storage projects declined 93%, from USD 2 571/kWh to USD 192/kWh. | D1 | supported |  | |
| 9 | T1-13 | window | Bifacial modules registered continuous growth in their market share, rising from 50% in 2023 (ITRPV, 2024) to 64% in 2024 (ITRPV, 2025). | D1 | supported |  | |
| 10 | T1-13 | window | Bifacial modules registered continuous growth in their market share, rising from 50% in 2023 to 64% in 2024. | D1 | supported |  | |
| 11 | T1-15 | window | National Institute of Solar Energy (NISE) an autonomous institute of the Ministry of New and Renewable Energy (MNRE), Government of India, serves as the apex national institution driving research, innovation, testing, and capacity building in the field of solar energy. | D1 | supported |  | |
| 12 | T1-15 | window | National Institute of Solar Energy (NISE) is an autonomous institute of the Ministry of New and Renewable Energy (MNRE), Government of India. | D1 | supported |  | |
| 13 | T2-05 | window | A sensitivity analysis relating PV system output uncertainty to uncertainty from each model found that uncertainty in the models for plane-of-array (POA) irradiance and effective irradiance are the dominant contributors to uncertainty in predicted daily energy. | D4 | supported | Stated in the cited passage; the window NLI used only implies it. | |
| 14 | T2-06 | window | Between 2010 and 2024, the global weighted average LCOE of utility-scale solar PV plants declined by 90%, from USD 0.417/kWh to USD 0.043/kWh. | D7 | supported |  | |
| 15 | T2-07 | window | Occurrence of outliers and data shifts lead to greater uncertainty and longer observation times when determining degradation rates. | D1 | supported |  | |
| 16 | T2-07 | window | Other recoverable losses may still be present, such as tracker outages or partial outages, even after removing soiling losses. | D2 | supported |  | |
| 17 | T2-08 | window | Furthermore, pyranometers typically consist of sensors packaged under single or double domed glass, whereas reference cells typically consist of silicon devices packaged under flat plate glass. | D5 | supported |  | |
| 18 | T2-10 | window | In a comparison of six irradiation models (Perez, Klucher, Hay&Davies, Isotrop, King, Reindl) against high-resolution measurement data for a 40° tilted, south-facing plane, best results were obtained with the Perez model for the given location in southern Germany. | D5 | supported |  | |
| 19 | T2-07 | joint | Methodologies compared for robustness in the presence of outliers, data shifts, and shorter measurement periods include the traditional linear fit method, classical decomposition, and Autoregressive Integrated Moving Average (ARIMA) modeling. | D1, D5 | supported | Supported by the two passages; the NLI premise omitted the linear-fit method, so it was right for an incomplete reason. The adopted rule does not verify this claim. | |
| 20 | T2-08 | joint | Thermopile pyranometers have a flat spectral response, whereas photovoltaic reference cells have a peaked, narrow, and nonuniform spectral response. | D1, D2 | supported | Supported by the two passages together. | |
| 21 | T2-10 | joint | Models used to transpose irradiance to a tilted plane or estimate sky diffuse irradiance include isotropic models, Hay and Davies, Klucher, Perez, King, and Reindl, along with others reviewed in Yang (2016). | D1, D4, D5 | supported |  | |
| 22 | T7-03 | joint | Conversion efficiencies increase linearly as cell temperatures decrease, and typical PV cells lose efficiency as temperatures rise at typical rates of -0.3 to -0.5% per degree C above STC. | D2, D3 | supported | Both halves stated, one in each passage. The adopted rule also needs the range-probe fix. | |
