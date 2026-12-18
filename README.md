# California Housing ML Prediction — Data Mining & Machine Learning Project

A clean, local, offline, and beginner-friendly Python project analyzing **20,640 California Housing census block groups** with structured data cleaning, 5 high-resolution EDA & diagnostic visualizations (3 EDA + 2 model evaluation), five regression models trained separately with zero code comments, and full comparison at the end.

---

## Project Idea

Predict each California district's `median_house_value` from geographic coordinates, median income, building age, housing/population counts, engineered per-household ratios, and `ocean_proximity`, then compare five classic regression algorithms fairly on the same held-out test split.

---

## Supervision & Research Team

- **Academic Supervisor:** Dr. Mohamed Farag
- **Teaching Assistant / Engineer:** Eng. Ahmed Abo El-Hegat

| # | Student Name | ID |
| :-: | :--- | :-: |
| 1 | Yosra Omar Mahmoud Ali | `623045` |
| 2 | Mohamed AbdAlazim Mohamed AbdAlazim | `623020` |
| 3 | Alaa Mohamed Mohamed Elsayed | `623133` |
| 4 | Abdulrahem Mohamed Abdulrahem Ibrahim Mohamed | `623177` |
| 5 | Youssef Ahmed Fawzy Nayel | `623261` |
| 6 | Ahmed Mohamed Zaki Mohamed Abdallah | `623252` |
| 7 | Asmaa Darwish Gharib Darwish Mostafa | `623274` |
| 8 | Moamen Mohamed Fathy Abdelzaher | `623138` |
| 9 | Omar Khaled Hassan Hassanein | `623224` |

---

## Project Structure

```text
California-Housing-ML-Project/
├── California_Housing_Data_Mining_Project.ipynb   # Simple comment-free notebook (5 separate model cells)
├── run_pipeline.py                                # Standalone comment-free offline script
├── data/
│   ├── raw/california_housing.csv                 # Raw 20,640 x 10 California Housing CSV
│   └── processed/
│       ├── california_housing_clean.csv           # Cleaned & engineered CSV (20,640 x 15)
│       └── model_comparison_metrics.csv           # Held-out test metrics for all 5 models
├── reports/
│   ├── California_Housing_ML_Research_Paper.pdf   # Formal 10-section academic paper (Obour cover, 6 pages)
│   ├── California_Housing_ML_Research_Paper.docx  # Editable Word version of the research paper
│   ├── California_Housing_ML_Guide_AR.pdf         # Egyptian Arabic explanation guide (8 pages)
│   └── figures/                                   # 5 saved 150-DPI charts (01..05)
├── requirements.txt
└── README.md
```

---

## Data Cleaning & Feature Engineering

- **Raw Scale:** `20,640` rows × `10` columns (`0` exact duplicates, 5 `ocean_proximity` categories).
- **Missing Values:** `207` missing entries in `total_bedrooms` (`1.00%`), imputed with the median (`435.0` on EDA export; strictly `X_train` median inside the ML split to prevent data leakage).
- **Census-Cap Flagging (Retained, Not Deleted):** `965` price-capped districts (`>= $500,001`, `is_value_capped`) and `1,273` age-capped districts (`>= 52` years, `is_age_capped`), plus `1,071` rows audited above the Tukey IQR fence (`$482,412.50`).
- **Engineered Ratios:** `rooms_per_household`, `bedrooms_per_room`, and `population_per_household`, paired with `pd.get_dummies` on `ocean_proximity` (`16` total ML input features).

---

## 5-Model Comparison (80/20 Split, `random_state=42`)

Trained individually (`16,512` train / `4,128` test) using `StandardScaler` fit strictly on `X_train`:

| Rank | Model | Test R² | Test MAE | Test RMSE | Test MAPE |
| :-: | :--- | ---: | ---: | ---: | ---: |
| **1** | **XGBoost Regressor** | **0.8408** | **$29,871.45** | **$45,670.78** | **16.95%** |
| 2 | Random Forest Regressor | 0.8067 | $32,302.64 | $50,326.58 | 18.26% |
| 3 | KNN Regressor (`n_neighbors=7`) | 0.7110 | $41,328.80 | $61,542.77 | 22.47% |
| 4 | Decision Tree Regressor (`max_depth=10`) | 0.6877 | $40,988.77 | $63,973.53 | 23.32% |
| 5 | Linear Regression | 0.5967 | $50,898.74 | $72,701.33 | 29.92% |

> **Notes:** `R²` measures share of target variance explained, not percentage accuracy. Top XGBoost drivers were `ocean_proximity_INLAND` (`54.69%`), `median_income` (`21.43%`), `population_per_household` (`5.32%`), `ocean_proximity_NEAR BAY` (`2.57%`), and `ocean_proximity_ISLAND` (`2.32%`). Because census values are capped at `$500,001`, predictions should not be extrapolated beyond that ceiling.

---

## Deliverables & Reports

- **Research Paper (PDF):** `reports/California_Housing_ML_Research_Paper.pdf`
- **Research Paper (Editable DOCX):** `reports/California_Housing_ML_Research_Paper.docx`
- **Arabic Team Explanation Guide (PDF):** `reports/California_Housing_ML_Guide_AR.pdf`

## How to Run Locally

1. Clone or download this repository and install dependencies (`pip install -r requirements.txt`).
2. Open `California_Housing_Data_Mining_Project.ipynb` in VS Code / Jupyter and click **Run All**, or execute `run_pipeline.py` directly offline.
