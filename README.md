# Customer Churn Prediction Using Data Mining Algorithms

Predicting which telecom customers are about to cancel their service, using
**Apriori association rule mining** (implemented from scratch) and an
**entropy-based Decision Tree (C4.5 style)** — about **80% accuracy** on
7,043 real customer records.

---

## Overview

Customer churn — subscribers cancelling their service — is one of the most
expensive problems in telecom: winning a new customer costs far more than
keeping one. This project builds a complete churn pipeline on the Telco
Customer Churn dataset to find at-risk customers and explain *why* they leave,
so a retention team can act before they do.

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data | Pandas, NumPy, SQLite |
| Visualisation | Matplotlib, Seaborn |
| Data mining | Apriori + association rules, implemented from scratch (`itertools`) |
| Classification | scikit-learn `DecisionTreeClassifier` (entropy / information gain) |
| Environment | Jupyter Notebook |

## Dataset

| | |
|---|---|
| Source | [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle, `WA_Fn-UseC_-Telco-Customer-Churn.csv`) |
| Size | 7,043 customers |
| Target | `Churn` (Yes / No) |
| Key features | tenure, contract type, monthly charges, internet service (fiber optic), payment method, tech support |

## Methodology

1. **Preprocessing** — convert `TotalCharges` to numeric, handle missing
   values, encode categorical columns
2. **Exploratory analysis** — churn rate by contract type, tenure band and
   monthly charges; correlation heatmaps and distribution plots
3. **Association rule mining (Apriori)** — find itemsets that frequently occur
   together among churners, using the Apriori principle (*every subset of a
   frequent itemset is also frequent*) to prune candidates, then derive rules
   with support, confidence and lift
4. **Classification (Decision Tree, C4.5 style)** — entropy / information gain
   splits; depth limited to 6 and at least 20 samples per split to avoid overfitting
5. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC and a confusion matrix
6. **Feature importance** — which attributes drive churn most

## Results

| Metric | Result |
|---|---|
| Accuracy | ~80% |
| Highest-risk segment | Month-to-month contract + fiber optic internet |
| Top predictors | Tenure, contract type, monthly charges |

## Business Insights

- **High risk:** month-to-month contract + fiber optic + high monthly charges
  (above ~$65) — churn rate around 85% in this segment
- **Retention idea:** offer these customers contract upgrades and loyalty discounts
- **Low risk:** customers on two-year contracts rarely churn
- Customers can be grouped into high / medium / low risk for targeted campaigns

## Project Structure

```
├── FINAL DRAFT.ipynb   main notebook: preprocessing, EDA, Apriori, Decision Tree, evaluation
└── README.md
```

## Getting Started

```bash
git clone https://github.com/karthikeya-kompella/Customer-Churn-Prediction-Using-Data-Mining-Algorithms.git
cd Customer-Churn-Prediction-Using-Data-Mining-Algorithms
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Download the dataset from Kaggle, update the `read_csv(...)` path in the first
cells to where you saved it, then:

```bash
jupyter notebook "FINAL DRAFT.ipynb"
```

## Future Improvements

- Compare with Random Forest, XGBoost and LightGBM
- Handle class imbalance with SMOTE or class weights
- Serve predictions through a FastAPI endpoint
- Build a churn-risk dashboard

## Author

**Karthikeya Kompella** — B.Tech CSE (Data Analytics), VIT-AP University ·
[GitHub](https://github.com/karthikeya-kompella) ·
[LinkedIn](https://www.linkedin.com/in/karthikeyakompella/)
