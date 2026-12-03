# Predicting Damage from Wildlife Strikes on Aircraft

**DATA 230 – Data Intelligence and Visualization · Group 2 · Final Project**

When an aircraft hits a bird or other animal, will the aircraft be damaged? This project analyzes the **FAA National Wildlife Strike Database (1990–2025)**, finds what drives damage, and builds a machine learning model that ranks strikes from most to least likely to cause damage. Results are presented in **Power BI**, **Streamlit** and **Tableau** dashboards.

📄 **Full technical report:** [`DATA230_Report.pdf`](DATA230_Report.pdf) · 📊 **Slides:** [`DATA230_Final_Presentation (1).pptx`](<DATA230_Final_Presentation (1).pptx>)

---

## Key results

| Finding | Number |
|---|---|
| Assessed strikes analyzed | ~234,000 |
| Overall damage rate | **9.6%** (about 1 in 10) |
| Most damaging species (min. 500 strikes) | White-tailed deer **86%**, turkey vulture **57%**, Canada goose **55%** |
| Large animals in flocks of 11–100 | **74%** damaged |
| Strikes above 500 ft vs. on the ground | ~**2×** as damaging |
| Wings + engines | **54%** of all damaged parts |

### Machine learning (test set: strikes from 2022 onward)

| Model | PR-AUC (95% CI) | ROC-AUC |
|---|---|---|
| EDA rule (size × number struck) | 0.236 | 0.761 |
| Logistic regression | 0.389 | 0.829 |
| Random forest | 0.427 | 0.849 |
| **Gradient boosting (champion)** | **0.432** (0.415–0.449) | **0.852** |

- Random guessing scores PR-AUC **0.059** (the test damage rate), so the champion is **7.3× better than guessing**.
- The **riskiest 1%** of strikes flagged by the model were **78%** damaged; the bottom 80% only **2%**.
- Reviewing the **riskiest 10%** of strikes finds **58%** of all damaging strikes.
- **SHAP:** species is the top driver (24%), followed by aircraft model (9%), size × number struck (7%), operator (7%) and phase of flight (6%).

---

## Repository structure

```
FAA-wildlife-strike/
├── cleaningNeda updated/          Final notebooks
│   ├── wildlife_cleaning_v4 (1).ipynb   1. Data cleaning → clean_wildlife.parquet
│   ├── WILDLIFE_EDA_v3 (1).ipynb        2. Exploratory data analysis
│   └── WILDLIFE_ML.ipynb                3. Machine learning + SHAP
├── ml_outputs/                    Model metrics, predictions, gains curve, SHAP values
│   └── figures/                   ML charts (curves, calibration, SHAP, what-if)
├── powerbi_dashboard/
│   └── wildlife_power_bi.pbix     Power BI report (6 pages)
├── streamlit_dashboard/           Interactive web app (Python)
│   ├── app.py                     Entry point
│   ├── page_overview.py · page_drivers.py · page_ml.py · common.py
│   ├── prepare_data.py            Rebuilds data/ from the cleaned parquet + ml_outputs
│   ├── requirements.txt
│   └── data/                      Data files the app reads
├── tableau_dashboard/
│   └── FAA_Wildlife_Strike_Risk_Dashboard.twbx
├── visualizations/                Exported EDA charts (PNG)
├── DATA230_Report.pdf             Final technical report
├── DATA230_Final_Presentation (1).pptx   Final presentation
├── Group 2 DATA 230 Mid-Presentation.pptx
├── WILDLIFE_EDA_revised (1).ipynb        Mid-term EDA (earlier version)
└── midpresentation_cleaning.ipynb        Mid-term cleaning (earlier version)
```

---

## Data

- **Source:** [FAA National Wildlife Strike Database](https://wildlife.faa.gov/)
- **Raw size:** ~362,000 reported strikes.
- **Target:** `DAMAGE_TARGET` = 1 if the aircraft was damaged, 0 if not.
- Strikes that were **never assessed** for damage (~128,000) are excluded from the damage analysis and the model, leaving ~234,000 assessed strikes.

---

## Methodology

### 1. Cleaning (`wildlife_cleaning_v4`)
- Standardized hidden missing values (e.g. `"UNKNOWN"` placeholders) to true missing values.
- Built the damage target and kept only assessed strikes for modeling.
- Mapped range codes (number seen / struck) and created time features (season, hour, month).
- Excluded **leakage** columns that are only known after damage occurs: repair costs, `DAM_*` (damaged parts) and `STR_*` (struck parts).
- Exported `clean_wildlife.parquet`.

### 2. Exploratory data analysis (`WILDLIFE_EDA_v3`)
- Damage rates by species, animal size, number struck, phase of flight, altitude, month, hour and state.
- Trend over time: reported strikes rose sharply while the damage rate fell, largely because more minor strikes are now reported.

### 3. Machine learning (`WILDLIFE_ML`)
- **Time-based split:** train on strikes before 2022, test on 2022 onward (validation 2019–2021 for model selection).
- **Models:** EDA rule baseline, logistic regression, random forest, gradient boosting.
- **Features:** information known at the time of the strike (species, size, number struck, phase, height, speed, aircraft type and mass, operator, airport, time) plus missing-value flags and a size × number-struck interaction. High-cardinality categories use target encoding.
- **Metric:** PR-AUC, since damage is rare (~6% of test strikes) and accuracy would be misleading. Also reported: ROC-AUC, bootstrap 95% CIs, precision/recall at top-k, calibration.
- **Explainability:** SHAP (global importance, beeswarm, waterfall examples) and permutation importance; ablations show the EDA-derived features reach ~98% of full-model performance.

---

## Dashboards

### Power BI (`powerbi_dashboard/wildlife_power_bi.pbix`)
Six-page interactive report with a page navigator:
1. **Overview:** KPIs, strikes and damage rate over time
2. **When & Where:** month × hour heatmap, damage rate by state
3. **What drives damage:** size × number struck matrix, species, phase of flight, altitude
4. **Aircraft parts:** damage rate per part and share of all damage
5. **Key influencers:** Power BI AI analysis (key influencers and top segments)
6. **ML results:** model KPIs, risk tiers, gains curve, SHAP importance

Open with **Power BI Desktop** (Windows, free).

### Streamlit (`streamlit_dashboard/`)
```bash
cd streamlit_dashboard
pip install -r requirements.txt
python -m streamlit run app.py
```
The app opens at `http://localhost:8501`. To rebuild its data after re-running the notebooks:
```bash
python prepare_data.py path/to/clean_wildlife.parquet path/to/ml_outputs
```

### Tableau (`tableau_dashboard/FAA_Wildlife_Strike_Risk_Dashboard.twbx`)
Open with Tableau Desktop or Tableau Public.

---

## How to reproduce

1. Download the FAA wildlife strike data from <https://wildlife.faa.gov/>.
2. Run `wildlife_cleaning_v4` (Google Colab), which produces `clean_wildlife.parquet`.
3. Run `WILDLIFE_EDA_v3` with that parquet file.
4. Run `WILDLIFE_ML`, which writes `ml_outputs/` (metrics, predictions, SHAP, figures).
5. Open the dashboards (see above).

**Python libraries:** pandas, numpy, pyarrow, scikit-learn, shap, matplotlib, seaborn, plotly, streamlit.



## Acknowledgments

Data: Federal Aviation Administration, National Wildlife Strike Database. Course: DATA 230, San José State University.
