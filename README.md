# Banking Credit Risk Prediction

An end-to-end machine learning project for predicting whether a borrower is likely to experience serious delinquency within two years.

## Project Overview

Credit risk assessment is an important problem in banking and lending. The objective of this project is to use historical borrower information to identify customers who are more likely to become seriously delinquent.

The project follows a practical machine-learning workflow:

1. Business problem definition
2. Data exploration and validation
3. Data cleaning and outlier treatment
4. Missing-value handling
5. Feature engineering
6. Train/test split
7. Logistic regression modelling
8. Statistical model validation
9. Multicollinearity analysis using VIF
10. Feature selection using statistical significance
11. Class-imbalance analysis
12. SMOTE-based oversampling
13. Final model evaluation using class-wise performance

## Dataset

The notebook uses the **Give Me Some Credit** dataset with 150,000 records and 12 original columns.

The target variable is:

- `SeriousDlqin2yrs` — whether the borrower experienced serious delinquency within two years.

The original dataset contains variables related to:

- Monthly credit utilization
- Age
- Past-due payment history
- Debt ratio
- Monthly income
- Open credit lines and loans
- 90-day late payments
- Real-estate loans
- 60–89 day late payments
- Number of dependents

The notebook loads the raw dataset from a public GitHub-hosted CSV and later uses a cleaned version from the same dataset source. The raw/cleaned datasets are intentionally not committed to this repository.

## Data Cleaning & Feature Engineering

The project investigates and handles several data-quality issues, including:

- Missing monthly income
- Missing number of dependents
- Invalid/outlier age values
- Extreme debt-ratio values
- Extreme credit-line counts
- Invalid late-payment values such as 96 and 98
- Extreme real-estate loan counts
- Outliers in monthly credit utilization

Techniques demonstrated include:

- Median imputation
- Missing-value indicator variables
- Flooring and capping
- Outlier replacement
- Feature creation

Examples of engineered variables include:

- `util_new`
- `age_new`
- `num_30_59_dpd_new`
- `DebtRatio_new`
- `MonthlyIncome_new`
- `MonthlyIncome_ind`
- `Open_Credit_lines_new`
- `num_90_dpd_new`
- `Real_estate_loans_new`
- `num_60_dpd_new`
- `NumberOfDependents_new`

## Model

The main predictive model is **Logistic Regression implemented with `statsmodels.Logit`**.

This choice is particularly useful for credit-risk modelling because the model provides statistical inference, including:

- Coefficients
- Standard errors
- z-statistics
- p-values
- Confidence intervals
- Log-likelihood
- Pseudo R-squared
- Likelihood-ratio statistics

## Model Validation

The project evaluates the model on both training and unseen test data.

Before handling class imbalance, the model achieved approximately:

- Train accuracy: **93.60%**
- Test accuracy: **93.66%**

However, accuracy alone was found to be misleading because the target classes are imbalanced.

The notebook therefore evaluates class-wise performance and identifies poor detection of the minority delinquency class.

## Class Imbalance & SMOTE

The target distribution is highly imbalanced:

- Non-delinquent: 139,974
- Delinquent: 10,026

Because the business objective is particularly concerned with identifying delinquent borrowers, the notebook applies **SMOTE (Synthetic Minority Over-sampling Technique)** to the training data.

After SMOTE, the final logistic-regression model achieves approximately:

| Metric | Test Result |
|---|---:|
| Class 0 accuracy | 77.26% |
| Class 1 accuracy / recall | 72.02% |

This demonstrates an important machine-learning lesson: a model with high overall accuracy can still perform poorly on the minority class that matters most to the business.

## Multicollinearity

Variance Inflation Factor (VIF) is used to investigate multicollinearity among predictors.

The variables examined have VIF values below the project's stated threshold of concern, with the highest observed value around **3.56**.

## Feature Selection

Statistical significance is considered using p-values from the logistic-regression model.

`DebtRatio_new` is removed from the final model based on the project's p-value-based feature-selection process.

## Project Level

**Current level: Intermediate / Upper-Intermediate Machine Learning Project**

The project goes beyond a basic beginner project because it includes:

- Real-world banking/credit-risk problem framing
- 150,000-row dataset
- Data-quality investigation
- Missing-value treatment
- Outlier treatment
- Feature engineering
- Statistical logistic regression
- VIF-based multicollinearity analysis
- Statistical feature selection
- Class-imbalance diagnosis
- SMOTE
- Train/test validation
- Class-wise evaluation
- Business-oriented interpretation of model performance

It is **not yet an expert-level production ML project** because the current notebook does not implement a production deployment pipeline, automated preprocessing pipeline, cross-validation/model comparison framework, threshold optimization, probability calibration, model monitoring, or a production API/application.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Statsmodels
- Scikit-learn
- Imbalanced-learn
- Google Colab

## Repository Structure

```text
banking-credit-risk-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── Banking_Credit_Risk_Project.ipynb
│
├── data/
│   └── README.md
│
└── models/
    └── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/chandhu235/banking-credit-risk-ml.git
cd banking-credit-risk-ml
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Open the notebook

Open:

```text
notebooks/Banking_Credit_Risk_Project.ipynb
```

The notebook can be run in Google Colab or a local Jupyter environment.

## Future Improvements

To take this project from intermediate to advanced/production-ready, the next improvements should include:

- Build a reproducible `Pipeline` using scikit-learn
- Compare Logistic Regression, Random Forest, XGBoost/LightGBM and other suitable classifiers
- Use Stratified K-Fold cross-validation
- Evaluate ROC-AUC and PR-AUC
- Optimize the classification threshold for credit-risk business costs
- Add precision, recall and F1-score
- Analyze the confusion matrix at multiple thresholds
- Add probability calibration
- Add feature-importance and SHAP explainability
- Save the trained model with a reproducible preprocessing pipeline
- Build a prediction API using FastAPI/Flask
- Add a simple Streamlit interface
- Add unit tests and automated training/evaluation
- Add model monitoring and data-drift checks

## Author

**Chandrahaas B.S.V.K.A**

GitHub: https://github.com/chandhu235

---

This repository is intended as an educational and portfolio project demonstrating an end-to-end credit-risk machine-learning workflow.
