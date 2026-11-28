# Telco Customer Churn: Prediction & Customer Segmentation

## Project Overview

This project analyzes customer churn for a telecommunications company. The goal is to identify customers who are likely to leave, understand the factors associated with churn, and discover customer segments that can benefit from targeted retention strategies.

The analysis uses the IBM Telco Customer Churn dataset, which contains **7,043 customers and 21 original columns**.

## Business Questions

- Which customer characteristics are associated with a higher churn rate?
- How effectively can machine learning models identify customers who are likely to churn?
- Which customer segments have the highest churn risk?
- What practical retention strategies could the business consider?

## Project Workflow

1. **Data cleaning**
   - Convert `TotalCharges` to a numeric data type.
   - Handle 11 missing `TotalCharges` values. These records have `tenure = 0`, so the values are filled with `0`.
   - Remove the customer identifier.
   - Encode the target as `Churn_flag` (`1` = churned, `0` = stayed).
   - Inspect duplicate rows and document why they are retained.

2. **Exploratory data analysis (EDA)**
   - Examine the churn distribution.
   - Compare numerical features for churned and retained customers.
   - Analyze churn rates across customer categories.
   - Explore relationships between tenure, contract type, charges, and churn.

3. **Feature engineering and preprocessing**
   - Create `AvgChargePerMonth` and `NumServices`.
   - Encode binary and categorical variables.
   - Split the data into training and test sets using stratification.
   - Fit feature scaling on the training data to avoid data leakage.

4. **Classification**
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Decision Tree
   - Random Forest
   - Support Vector Machine (SVM)
   - Grid search for SVM hyperparameter tuning

5. **Model evaluation and interpretation**
   - Compare Accuracy, Precision, Recall, and F1-score.
   - Pay particular attention to recall and F1-score for the churn class because missing a customer who is about to leave may be costly.
   - Examine Random Forest feature importances and Logistic Regression coefficients.

6. **Customer segmentation**
   - Apply K-Means to scaled customer features without using the churn label.
   - Compare cluster counts using inertia and silhouette scores.
   - Profile seven customer segments and suggest a retention action for each.

7. **Monthly charge estimation**
   - Train a Linear Regression model to estimate `MonthlyCharges`.
   - Discuss why the near-perfect score is expected from the structure of the data and should not be interpreted as evidence of a highly generalizable model.

## Key Findings

- Approximately **26.5%** of customers in the dataset churned.
- Churn is substantially higher among month-to-month customers (**42.7%**) than among customers with one-year (**11.3%**) or two-year contracts (**2.8%**).
- Customers using fiber-optic internet had a churn rate of **41.9%**; electronic-check users had a churn rate of **45.3%**.
- Customers without tech support had a churn rate of **41.6%**, compared with **15.2%** among customers with tech support.
- Churned customers generally had shorter tenure than retained customers.
- Class-weighted Logistic Regression and SVM achieved recall of approximately **0.79** and F1-score of approximately **0.62** for the churn class. Their accuracy was lower than that of some alternatives, illustrating why accuracy alone is not sufficient for this imbalanced classification problem.
- The seven-cluster K-Means solution identified two particularly high-risk groups: **New High-Risk Customers** (53% churn) and **High-Value At-Risk Customers** (41% churn).

*The figures above are reported from the analysis in this notebook and may vary if the data or modeling process changes.*

## Business Recommendations

1. Improve onboarding and early-life support for new customers.
2. Encourage month-to-month customers to consider longer-term contracts.
3. Consider support-service bundles for customers at elevated risk.
4. Encourage payment methods associated with lower churn in this dataset.
5. Prioritize retention outreach for high-risk and high-value customer segments.

These are data-driven recommendations, not proof that the proposed interventions will cause churn to decrease. Their impact should be tested with controlled experiments and business outcome tracking.

## Tools and Libraries

- Python
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn

## Repository Structure

```text
telco-churn-analysis/
├── data/
│   └── Telco-Customer-Churn.csv   # Add the dataset here; it is not included
├── telco_churn_analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/telco-churn-analysis.git
cd telco-churn-analysis
```

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download the IBM Telco Customer Churn CSV dataset and place the file at:

```text
data/Telco-Customer-Churn.csv
```

The notebook currently reads the CSV using:

```python
pd.read_csv("Telco-Customer-Churn.csv")
```

Therefore, either place the CSV in the same directory as the notebook, or update that line to:

```python
pd.read_csv("data/Telco-Customer-Churn.csv")
```

Make sure the filename and path match exactly.

### 5. Run the notebook

```bash
jupyter notebook
```

Open `telco_churn_analysis.ipynb` and run the cells from top to bottom.

## Limitations

- The dataset is a single snapshot and does not provide a time-based view of churn.
- There is no retention-offer cost information, so the decision threshold cannot be optimized using a financial cost matrix.
- The models are evaluated on one train/test split; cross-validation would provide a more stable comparison.
- Correlation between `tenure`, `MonthlyCharges`, and `TotalCharges` makes individual coefficients and feature importances harder to interpret.
- The choice of seven K-Means clusters is a business-oriented trade-off; the highest silhouette score occurs at two clusters.
- The very high R² in the MonthlyCharges regression is expected because the bill is closely related to the services a customer subscribes to. It should not be treated as evidence of broad predictive power.

## Future Improvements

- Use cross-validation and end-to-end preprocessing pipelines.
- Test gradient boosting models such as XGBoost or LightGBM.
- Tune the classification threshold using a business cost matrix.
- Explore permutation importance or SHAP for model interpretation.
- Compare additional methods for handling class imbalance.
- Deploy the selected model in a small API or Streamlit application.

## Notes

This repository contains the analysis notebook and project documentation. The dataset is not included in the repository; add it locally as described above. Check the dataset's source and license terms before redistributing it.
