# 🏠 Kaggle House Prices: Advanced Regression Techniques

![Kaggle Score](https://img.shields.io/badge/Kaggle-0.12230-blue.svg)
![Status](https://img.shields.io/badge/Rank-Top_400-green.svg)

This repository contains my solution for the [Kaggle House Prices Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). The goal is to predict sales prices for residential homes in Ames, Iowa, using 79 explanatory variables.

## 🚀 Strategy & Methodology
To reach a score of **0.12230**, I focused on optimizing the **Bias-Variance Tradeoff** through a multi-stage pipeline.

### 1. Data Preprocessing & Statistical Alignment
* **Target Normalization**: Applied `log1p` transformation to `SalePrice` to convert the skewed distribution into a **Bell Curve**. This satisfies the normality assumption for linear models.
* **Feature Skewness Correction**: Identified numeric features with skewness > 0.75 (e.g., `LotArea`) and applied log-transformation to linearize their relationship with the target.
* **Surgical Imputation**: Handled missing values based on domain logic (e.g., filling `PoolQC` with 'None' rather than the mode).

### 2. Feature Engineering
* **Domain Integration**: Created interaction features such as `TotalSF` (Total Square Footage) and `TotalBath` to provide the model with high-impact global metrics.
* **Robust Scaling**: Used `RobustScaler` to minimize the influence of outliers on the regression coefficients.

### 3. Model Architecture (The Ensemble)
I implemented a **Stacked CV Regressor** to balance bias and variance:
* **Linear Specialists (Low Variance)**: Lasso and Ridge regressions to handle global trends and prevent overfitting via L1/L2 regularization.
* **Non-Linear Specialists (Low Bias)**: Gradient Boosting and LightGBM to capture complex, "branching" house-valuation rules.
* **The Manager (Meta-Model)**: A final Lasso model that learns how to weighted-average the base models based on out-of-fold predictions.



## 📈 Performance Evolution
| Milestone | RMSE Score | Strategy Change |
| :--- | :--- | :--- |
| **Baseline** | 0.14614 | Basic Random Forest |
| **V2** | 0.12403 | Feature Engineering & Simple Averaging |
| **V3 (Latest)**| **0.12230** | Stacked CV Ensemble & Skew Correction |

## 🛠️ Installation
```bash
pip install -r requirements.txt
# Requirements: pandas, numpy, scikit-learn, mlxtend, lightgbm
