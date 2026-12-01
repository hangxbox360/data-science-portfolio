# Data Science Portfolio · Tanapat Wareechol

Four end-to-end notebooks: cleaning real data, answering business questions, and building models that are
evaluated honestly (cross-validation on training data, one held-out test set used once).
Rewritten and extended from my earlier Colab work and teaching notebooks.

| # | Notebook | Business question | Skills shown | Result |
|:--:|:--|:--|:--|:--|
| 01 | [Lending Club loans](01_loan_data_cleaning.ipynb) | Which loans will default, using only what is known at issue time? | Removing leakage and empty columns, type fixing, missing values, EDA, logistic regression | Test ROC AUC 0.70 (CV 0.71); default rate 6% for grade A vs 34% for grade G |
| 02 | [Kickstarter projects](02_kickstarter_eda.ipynb) | What makes a crowdfunding campaign succeed? | Date parsing, filtering, feature creation, `groupby`, pivot tables, charts | Success falls from 54% (goal < $1k) to 8% (goal > $100k) |
| 03 | [Airline passenger satisfaction](03_airline_satisfaction_classification.ipynb) | Which passengers are satisfied, and what drives it? | Encoding, imputation, comparing 4 classifiers with 5-fold CV, confusion matrix, ROC, feature importance | Random forest 96% test accuracy; online boarding and wifi matter most |
| 04 | [Advertising vs sales](04_advertising_regression.ipynb) | Where should the next advertising dollar go? | Simple / multiple regression, interaction terms, CV model selection, residual checks | CV R² 0.96 with TV × Radio interaction; radio gives ~4× the lift of TV at the median mix |

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

Notebook 01 downloads its data automatically. For the others, put the CSV files in `data/` (see
[data/README.md](data/README.md)); datasets are not stored in this repository.

## Tools
Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter / Google Colab

Also see my Thai-language teaching notebooks: [Python-Teaching-Materials](https://github.com/hangxbox360/Python-Teaching-Materials).
