# Predicting Sneaker Resale Premiums on StockX

## Objective

Built and compared machine learning models to predict the resale price premium of Nike Off-White and Yeezy sneakers on StockX, using style, colorway, shoe size, buyer region, and days since retail release — providing a data-driven framework for resellers to prioritize buy decisions at launch.

---

## Methodology

- **Data:** StockX 2019 Data Challenge (~100K authenticated transactions, September 2017 – February 2019), sourced via Kaggle (`hudsonstuck/stockx-data-contest`). Target variable engineered as `price_premium = (sale_price − retail_price) / retail_price`.
- **EDA:** Assessed missingness using the MCAR/MAR/MNAR framework; applied Tukey fences for outlier detection; produced distribution, brand-level, and temporal visualizations to characterize the right-skewed premium distribution.
- **Feature Engineering:** Parsed order and release dates to construct `days_since_release`; label-encoded `sneaker_name` and `buyer_region`; binary-encoded brand (Off-White vs. Yeezy); cleaned price columns for string formatting artifacts from the raw CSV.
- **Models:** Compared a Linear Regression baseline against a Random Forest Regressor (100 estimators), evaluated on RMSE, MAE, and R² across an 80/20 train-test split (`random_state=42`) with 5-fold cross-validation.
- **Interpretability:** Extracted Mean Decrease Impurity feature importances from the Random Forest, with explicit causal caveat: importance rankings reflect predictive signal, not causal effect.
- **Dashboard:** Streamlit app deployed to Streamlit Community Cloud allowing resellers to input sneaker characteristics and receive a predicted resale premium with uncertainty bounds.

---

## Key Findings

- **Sneaker name** (silhouette + collaboration) and **retail price** are the dominant predictors of resale premium — Off-White × Nike silhouettes (Air Jordan 1, Presto, Blazer Mid) generate substantially higher premiums than Yeezy 350s at equivalent retail prices.
- **Random Forest outperforms Linear Regression** on all metrics, consistent with the non-linear, categorical structure of the prediction problem.
- **Timing matters:** Sales 3–5 weeks before the official release date capture the highest premiums; the first 9 weeks post-release represent the lowest-premium window as market supply peaks.
- **Primary limitation:** The dataset covers only two brand/collaboration lines; generalization to the broader sneaker market (Jordans, Dunks, New Balance) requires retraining on a wider transaction sample.

---

## Stack

`Python` · `pandas` · `scikit-learn` · `seaborn` · `matplotlib` · `Streamlit` · `kagglehub`

---

*Capstone project for ECON 3916 — Financial Econometrics, Northeastern University. All AI interactions documented via the P.R.I.M.E. framework per course policy.*
