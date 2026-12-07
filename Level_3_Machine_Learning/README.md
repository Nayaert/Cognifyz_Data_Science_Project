# Cognifyz Technologies – Data Science Internship Project

This project covers all tasks listed in the supplied Cognifyz Data Science PDF:
- Level 1: Data exploration/preprocessing, descriptive analysis, geospatial analysis
- Level 2: Table booking/online delivery, price range analysis, feature engineering
- Level 3: Predictive modelling, customer preference analysis, data visualization

## 1. Setup
1. Install Python 3.11 or 3.12 (recommended).
2. Open this project folder in VS Code.
3. Open Terminal > New Terminal.
4. Create and activate a virtual environment:

Windows PowerShell:
    py -m venv .venv
    .\.venv\Scripts\Activate.ps1

If `py` is not recognized, try:
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

5. Install packages:
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

## 2. Run each level
Run commands from the project root folder:

    python level1/level1_analysis.py
    python level2/level2_analysis.py
    python level3/level3_analysis.py

The scripts read `data/Dataset.csv` and save results under `outputs/`.
Open the generated PNG charts and `restaurant_locations.html` in a browser.

## 3. Important data notes
- The dataset has 9,551 rows and 21 columns.
- `Cuisines` has 9 missing values; the other columns have no missing values.
- `Aggregate rating` has 2,148 zero values, labelled `Not rated` in `Rating text`.
  Zero is a meaningful "Not rated" category in this dataset; do not silently replace it with the average.
- `Switch to order menu` contains only `No` and has no variation, so it is not useful as a model feature.
- `Rating color` and `Rating text` are derived from the rating; they are excluded from the predictive model to avoid target leakage.
- Cost values use different currencies across countries. Do not compare `Average Cost for two` globally as if all values were in one currency.

## 4. Submission
The supplied PDF says to choose any 2 of the 3 levels, but it also asks interns to keep a separate file for each level. This project contains all 3 so you can complete the full set; confirm with your coordinator whether all 3 are required.
The PDF also requests a professional video demonstrating completed tasks and a LinkedIn post tagging Cognifyz Technologies with:
#cognifyztechnologies #cognifyz #cognifyztech

Before submission, inspect every chart and result, add your own explanations, and make sure you can explain the code. Do not submit copied work without understanding it.
