# Credit Card Default Risk Prediction

Binary classification: predict whether a credit card customer will **default on next month's payment**.

**Dataset:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 Taiwanese customers, 23 features, target `default payment next month` (~22% default).

## Setup & run
```bash
pip install -r requirements.txt
python credit_default.py   # EDA + train 4 models, saves charts to outputs/ and best model to models/
python app.py              # start the website at http://127.0.0.1:5000
```
Put the dataset at `data/default of credit card clients.xls`.

## Website
| Page | What it does |
|---|---|
| **Predict** (`/`) | Enter a customer's profile and 6 months of repayment status, bills and payments. Returns the chance of default, a low/medium/high risk band, and the warning signs the model sees. Has example "reliable" and "struggling" customers. |
| **Model results** (`/results`) | Score table for all 4 models, feature importance, and the EDA/evaluation charts. |
| **API** (`POST /api/predict`) | JSON in (the 23 raw fields), probability out. |

## Project structure
```
credit_default.py   training pipeline (EDA, features, 4 models, evaluation)
features.py         cleaning + feature engineering shared by training and the website
app.py              Flask web app
templates/          HTML pages
static/style.css    styling (light + dark mode, mobile friendly)
outputs/            charts + model_comparison.csv
models/             saved best model + summary.json
```

## Pipeline
| Step | What's done |
|---|---|
| Cleaning | Drop ID and duplicates. Merge undocumented EDUCATION (0,5,6→4) and MARRIAGE (0→3) codes |
| EDA | Target balance, default rate by sex/education/marriage, limit & age distributions, repayment status vs default, correlation heatmap |
| Feature engineering | `NUM_DELAYS`, `MAX_DELAY`, `AVG_PAY_STATUS`, `AVG_BILL`, `AVG_PAYMENT`, `TOTAL_PAYMENT`, `CREDIT_UTILIZATION`, `AVG_UTILIZATION`, `PAY_TO_BILL_RATIO`, plus one-hot encoding of categoricals |
| Scaling | `StandardScaler` fit on the train split only (no leakage). 80/20 stratified split |
| Models | Logistic Regression, Decision Tree, Random Forest, SVM (RBF) |
| Imbalance | `class_weight="balanced"` on every model |
| Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, ROC curves, confusion matrices, RF feature importance |

## Notes
- Accuracy alone is misleading: predicting "no default" for everyone already scores ~78%. Use **ROC-AUC, Recall and F1** instead.
- The SVM is trained on a 10k stratified sample because RBF SVM scales roughly O(n²).
- Ideas for improvement: GridSearchCV tuning, SMOTE, XGBoost/LightGBM, decision-threshold tuning.
