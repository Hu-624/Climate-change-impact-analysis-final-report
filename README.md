# Thesis Project Overview

This project has two stages: a midterm model comparison stage (`01_midterm`) and a later interpretable climate impact-chain system (`02_impact_chain` + `03_societal_layer`).

## Project Structure

- `01_midterm/`: midterm scripts and notes (LR/RF/GBM/LSTM)
- `02_impact_chain/`: main impact-chain analysis scripts (table building, modeling, validation, scenarios)
- `03_societal_layer/`: societal-layer scripts (population/GDP download)
- `data/01_midterm/`: raw and intermediate data for the midterm stage (temperature, CO2, precipitation, wheat, merged table)
- `data/02_impact_chain/`: main impact-chain data and config files
- `data/03_societal_layer/`: societal-layer data
- `output/01_midterm/`: midterm outputs (LR/RF/GBM/LSTM comparison results and figures)
- `output/02_impact_chain/`: main impact-chain figures and report
- `output/03_societal_layer/`: societal-layer figures and scenario sub-tables

## Configurable Parameters

Config file: `data/02_impact_chain/impact_chain_config.json`

- `severity_weights`: component weights of the Severity indicator
  - `CO2`, `Temp`, `GlacierLoss`, `SeaLevel`, `Exposure`, `Damage`
- `scenario_growth_ppm_per_year`: annual CO2 growth under each scenario (ppm/year)
  - `Low emission`, `Medium emission`, `High emission`

Updating this JSON file will automatically affect:
- `build_impact_chain_dataset.py` (historical Severity)
- `impact_chain_analysis.py` (scenario simulation and Severity curves)

## Recommended Run Order

Run the following in PowerShell:

```powershell
python "e:\毕设\03_societal_layer\download_societal_indicators.py"
python "e:\毕设\02_impact_chain\download_glacier_data.py"
python "e:\毕设\02_impact_chain\download_sea_level_data.py"
python "e:\毕设\02_impact_chain\build_impact_chain_dataset.py"
python "e:\毕设\02_impact_chain\impact_chain_analysis.py"
```

## Key Outputs

- Midterm results: `output/01_midterm/` (`baseline_results.txt`, `model_comparison_results.txt`, `lstm_results.txt`, and related figures)
- Main report: `output/02_impact_chain/impact_chain_results.txt`
- Main scenarios: `output/02_impact_chain/impact_chain_scenarios_2021_2050.csv`
- Societal-layer figure: `output/03_societal_layer/fig_flood_population_exposure.svg`
- Societal-layer scenario sub-table: `output/03_societal_layer/scenarios_societal_columns_2021_2050.csv`

## Notes on Large Raw Datasets

Large raw datasets are not included in this GitHub repository due to GitHub file size limits. Specifically, the original FAOSTAT crop production file and GPCC monthly NetCDF files are excluded from version control.

The excluded raw files are:

- `data/01_midterm/Production_Crops_Livestock_E_All_Data_(Normalized).csv`
- `data/01_midterm/gpcc/full_data_monthly_v2022_1961_1970_10.nc`
- `data/01_midterm/gpcc/full_data_monthly_v2022_1971_1980_10.nc`
- `data/01_midterm/gpcc/full_data_monthly_v2022_1981_1990_10.nc`
- `data/01_midterm/gpcc/full_data_monthly_v2022_1991_2000_10.nc`
- `data/01_midterm/gpcc/full_data_monthly_v2022_2001_2010_10.nc`
- `data/01_midterm/gpcc/full_data_monthly_v2022_2011_2020_10.nc`

These datasets can be obtained from the official data providers:

- FAOSTAT Crops and Livestock Products: <https://www.fao.org/faostat/en/#data/QCL>
- GPCC Full Data Monthly Product: <https://opendata.dwd.de/climate_environment/GPCC/html/fulldata-monthly_v2022_doi_download.html>

The processed annual datasets used by the scripts are included in this repository, such as:

- `data/01_midterm/merged_timeseries_world_wheat_1961_2020.csv`
- `data/01_midterm/precip_annual.csv`

Therefore, the main analysis can be inspected and reproduced without storing the large raw files directly in GitHub.

## Notes

The societal-layer flood pressure, exposure, and damage are **proxy indicators** (illustrative), used to build an interpretable and reproducible impact chain, and are not equivalent to high-resolution inundation mapping results.
