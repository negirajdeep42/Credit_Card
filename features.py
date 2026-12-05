"""
Shared cleaning + feature engineering.
Used by BOTH credit_default.py (training) and app.py (website predictions),
so a customer entered on the website is transformed exactly like the training data.
"""
import pandas as pd

PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Raw input columns (the 23 original features, with PAY_0 renamed to PAY_1)
RAW_COLS = (["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
            + PAY_COLS + BILL_COLS + PAYAMT_COLS)

NEW_FEATURES = ["NUM_DELAYS", "MAX_DELAY", "AVG_PAY_STATUS", "AVG_BILL", "AVG_PAYMENT",
                "TOTAL_PAYMENT", "CREDIT_UTILIZATION", "AVG_UTILIZATION", "PAY_TO_BILL_RATIO"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Merge undocumented category codes into 'others'."""
    df = df.copy()
    # EDUCATION: 1=grad school, 2=university, 3=high school, 4=others (0,5,6 undocumented)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 1=married, 2=single, 3=others (0 undocumented)
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features and one-hot encode categoricals."""
    df = df.copy()
    # Repayment behaviour
    df["NUM_DELAYS"] = (df[PAY_COLS] > 0).sum(axis=1)       # months with a delay
    df["MAX_DELAY"] = df[PAY_COLS].max(axis=1)               # worst delay
    df["AVG_PAY_STATUS"] = df[PAY_COLS].mean(axis=1)

    # Bills & payments
    df["AVG_BILL"] = df[BILL_COLS].mean(axis=1)
    df["AVG_PAYMENT"] = df[PAYAMT_COLS].mean(axis=1)
    df["TOTAL_PAYMENT"] = df[PAYAMT_COLS].sum(axis=1)

    # Ratios (+1 avoids divide-by-zero)
    df["CREDIT_UTILIZATION"] = df["BILL_AMT1"] / (df["LIMIT_BAL"] + 1)
    df["AVG_UTILIZATION"] = df["AVG_BILL"] / (df["LIMIT_BAL"] + 1)
    df["PAY_TO_BILL_RATIO"] = (df["TOTAL_PAYMENT"]
                               / (df[BILL_COLS].sum(axis=1).clip(lower=0) + 1)).clip(upper=10)

    # One-hot encoding written out explicitly (drop-first) so it also works
    # for a single customer row coming from the website form
    df["SEX_2"] = (df["SEX"] == 2).astype(int)
    for v in (2, 3, 4):
        df[f"EDUCATION_{v}"] = (df["EDUCATION"] == v).astype(int)
    for v in (2, 3):
        df[f"MARRIAGE_{v}"] = (df["MARRIAGE"] == v).astype(int)
    return df.drop(columns=["SEX", "EDUCATION", "MARRIAGE"])
