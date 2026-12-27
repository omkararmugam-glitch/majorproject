# Dataset inventory and usage boundaries

## Public hourly PV meter records used

Open Power System Data. 2020. [Data Package Household Data, version 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/). Primary data from CoSSMic, see provider page. The package lists Creative Commons Attribution-International. [Hourly single-index CSV](https://data.open-power-system-data.org/household_data/2020-04-15/household_data_60min_singleindex.csv). SHA-256 15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60.

The 38,454 UTC rows contain cumulative meter energy. Only time, interpolation flags and nine PV channels were read for analysis. Values are differenced to hourly energy. An interval touching a channel-specific interpolation marker, missing endpoint, reset or non-hour step is excluded. Source preprocessing may still affect results. Channels share buildings and weather. These are nine series, not nine independent plants. Industrial2 peaks at 666.849 kWh in one interval. Investigate meter aggregation and scale before drawing physical conclusions. No label, production capacity or weather model inferred. Raw file stays outside version control.

## Candidate measured data

[DOE PVDAQ listing](https://catalog.data.gov/dataset/photovoltaic-data-acquisition-pvdaq-public-datasets) identifies CC BY 4.0 and [OEDI submission 4568](https://data.openei.org/submissions/4568). [Provider data layout](https://github.com/openEDI/documentation/blob/main/pvdaq.md). Potential source for aligned generation, irradiance and equipment metadata. No rows downloaded for this study. Confirm electrical side, meter units, filtering, timezone, site independence, allowable redistribution and availability of true archived weather before the next experiment.

## Local inputs

* Udaipur workbook, explicitly synthetic. Use only for pipeline and conditional-model diagnostics. The nameplate and temperature coefficient were declared for the experiment. The registry tag MEASURED is insufficient to establish real-world origin.
* HIT 2010 daylight module record. Filtered sampling and reused evaluation days. No new blind test claim. License and redistribution status require review.
* Historical weather measurements can support conditional experiments. Reanalysis is reconstructed history. Upcoming weather needs an archived issue time preceding each target. The OPSD experiment makes no weather requests.
* The solar library is literature, not training labels. Keep source licenses and provenance by document. No source PDFs distributed by this study.

## PVDAQ follow-up

The initial candidate assessment above is historical. The follow-up used the 2023 Solar Data Prize public meter and metadata files. Chris Deline, Kirsten Perry, Michael Deceglie, Matthew Muller, William Sekulic and Dirk Jordan. [Photovoltaic Data Acquisition (PVDAQ) Public Datasets](https://data.openei.org/submissions/4568), [DOI 10.25984/1846021](https://doi.org/10.25984/1846021). See [input table](REPRODUCIBILITY.md) and [screening and unit assumptions](PVDAQ_PROTOCOL.md). The review package contains derivative metrics and checksums only. The extended 9068 file covers a later period than the original system metadata dates. The per-channel metadata identifies AC power in kW. Verify timestamp treatment and meter scope before field use.

The [2023 holdout](PVDAQ_2023_PROTOCOL.md) also uses Colorado's two main AC inverter channels. Both must be present. The extended channel file is for signed meter diagnostics only. [Input links and replay instructions](REPRODUCIBILITY.md) and scripts/pvdaq_hashes.json identify the files.
