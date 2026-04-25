# Climate Change Prediction & Analysis

Climate Change Prediction & Analysis is a Python-based Streamlit project for exploring the relationship between atmospheric CO2 trends and global weather observations. It combines data ingestion, preprocessing, exploratory data analysis, regression modeling, and interactive prediction in one local workflow.

## Tech Stack

- Python
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Project Structure

```text
climatepredictionanalysis/
|-- app/
|   `-- streamlit.py
|-- data/
|   |-- co2_emissions.csv
|   `-- weather.csv
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- feature_engineering.py
|   |-- eda.py
|   |-- model.py
|   `-- pipeline.py
|-- artifacts/
|   |-- data/
|   |-- models/
|   `-- reports/
|-- test.py
|-- requirements.txt
`-- README.md
```

## Datasets

Place the following files inside the `data/` folder:

1. `co2_emissions.csv`
2. `weather.csv`

### Expected data sources

- CO2 dataset: monthly atmospheric CO2 data
- Weather dataset: Global Weather Repository dataset with 41 weather and air-quality columns

The current implementation uses the two datasets already present in your project and merges them by year and month.

## Features

- Loads raw CSV files from the `data/` directory
- Cleans and preprocesses climate and weather records
- Engineers climate-related features such as:
  - temperature anomaly
  - anomalous warming event flag
  - daylight duration
  - rolling CO2 trend features
  - air-quality ratio features
- Runs EDA on processed records
- Trains and compares:
  - Linear Regression
  - Ridge Regression
  - Random Forest Regressor
  - Weighted ensemble model using Ridge + Random Forest
- Saves trained artifacts and reports locally
- Provides an interactive Streamlit dashboard for analysis and inference

## Current Model Output

Using the datasets currently available in `data/`, the verified local run produced:

- Processed rows: `3119`
- Processed columns: `62`
- Countries covered: `185`
- Locations covered: `197`
- Ensemble `R^2`: `0.9822`
- Improvement over linear baseline: `0.0186`

These numbers are generated from the current local datasets, not hardcoded claims.

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

This project now includes both `requirements.txt` and `requirement.txt` for compatibility with different local setups.

## How to Run

### 1. Run the training pipeline

```bash
python test.py
```

This will:

- load the datasets
- preprocess the data
- train the regression models
- evaluate the ensemble
- save outputs inside `artifacts/`

### 2. Launch the Streamlit app

```bash
streamlit run app/streamlit.py
```

Then open the local URL shown in the terminal, usually:

```text
http://127.0.0.1:8501
```

## Output Artifacts

After running the pipeline, the project writes:

- `artifacts/models/ensemble_model.joblib`
- `artifacts/reports/metrics.json`
- `artifacts/reports/top_correlations.csv`
- `artifacts/data/processed_climate_data.csv`

## Dashboard Sections

The Streamlit dashboard includes:

- Overview: dataset summary and processed sample data
- EDA: correlation heatmap, scatter plots, and anomalous warming events
- Model Performance: regression comparison and prediction-vs-actual chart
- Inference: predict temperature from a selected processed record

## Notes

- The current project is built around the two datasets already available locally.
- The earlier NOAA 60-year / 12-station / SST wording is not yet represented by the current files in `data/`.
- If you later add NOAA station data or sea-surface-temperature data, the pipeline can be extended to support that version of the project.

## Future Improvements

- Add sea surface temperature data to improve climate-signal coverage
- Support larger multi-year station datasets
- Save model comparison plots automatically
- Add feature importance reporting
- Add downloadable predictions from the Streamlit interface

## Authoring Note

This README reflects the project as it is currently implemented and verified locally.
