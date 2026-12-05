"""
Credit Default Risk - web frontend (Flask)

Run:
    python credit_default.py   # once, trains + saves models/model.joblib
    python app.py              # then open http://127.0.0.1:5000
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from features import RAW_COLS, clean, engineer

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "model.joblib")
SUMMARY_PATH = os.path.join(BASE, "models", "summary.json")
OUTPUT_DIR = os.path.join(BASE, "outputs")

if not os.path.exists(MODEL_PATH):
    raise SystemExit("No trained model found. Run `python credit_default.py` first.")

bundle = joblib.load(MODEL_PATH)
MODEL, SCALER, COLUMNS = bundle["model"], bundle["scaler"], bundle["columns"]
with open(SUMMARY_PATH) as f:
    SUMMARY = json.load(f)

app = Flask(__name__)


@app.template_filter("num")
def num(v):
    """Show 3200.0 as 3200 in form fields; leave invalid text as typed."""
    return int(v) if isinstance(v, float) and v.is_integer() else v

# Labels used by the form
MONTHS = ["September", "August", "July", "June", "May", "April"]   # PAY_1..6 / BILL_AMT1..6 (2005)
PAY_STATUS = [(-2, "No credit use"), (-1, "Paid in full"), (0, "Paid minimum")] + \
             [(i, f"{i} month{'s' if i > 1 else ''} late") for i in range(1, 9)]

# Example customers for the "Load example" buttons
def _sample(limit, sex, edu, mar, age, pays, bills, amts):
    d = {"LIMIT_BAL": limit, "SEX": sex, "EDUCATION": edu, "MARRIAGE": mar, "AGE": age}
    for i in range(6):
        d[f"PAY_{i+1}"], d[f"BILL_AMT{i+1}"], d[f"PAY_AMT{i+1}"] = pays[i], bills[i], amts[i]
    return d


SAMPLES = {
    "low": _sample(240000, 2, 2, 1, 38, [-1] * 6,
                   [15000, 12000, 18000, 14000, 16000, 13000], [12000, 18000, 14000, 16000, 13000, 15000]),
    "high": _sample(50000, 1, 3, 2, 27, [2, 2, 2, 0, 0, 0],
                    [48500, 47200, 46100, 44800, 43900, 42500], [0, 1600, 0, 1700, 1600, 1500]),
}

FEATURE_LABELS = {
    "MAX_DELAY": "Worst payment delay", "PAY_1": "Last month's repayment status",
    "NUM_DELAYS": "Number of late months", "AVG_PAY_STATUS": "Average repayment status",
    "PAY_2": "Repayment status 2 months ago", "CREDIT_UTILIZATION": "Credit utilization",
    "TOTAL_PAYMENT": "Total paid (6 months)", "AVG_UTILIZATION": "Average utilization",
    "AVG_PAYMENT": "Average monthly payment", "PAY_AMT1": "Last month's payment",
}


def predict_one(raw: dict) -> dict:
    """raw: dict of the 23 original inputs -> probability + explanation."""
    row = pd.DataFrame([{c: float(raw[c]) for c in RAW_COLS}])
    feats = engineer(clean(row)).reindex(columns=COLUMNS, fill_value=0)
    prob = float(MODEL.predict_proba(SCALER.transform(feats))[0, 1])

    if prob < 0.30:
        band = "low"
    elif prob < 0.50:
        band = "medium"
    else:
        band = "high"

    f = feats.iloc[0]
    facts = [
        ("Late months (last 6)", f"{int(f['NUM_DELAYS'])} of 6", f["NUM_DELAYS"] >= 2),
        ("Worst delay", "On time" if f["MAX_DELAY"] <= 0 else f"{int(f['MAX_DELAY'])} month(s)", f["MAX_DELAY"] >= 2),
        ("Credit utilization", f"{f['CREDIT_UTILIZATION']:.0%}", f["CREDIT_UTILIZATION"] > 0.8),
        ("Paid vs billed (6 months)", f"{f['PAY_TO_BILL_RATIO']:.0%}", f["PAY_TO_BILL_RATIO"] < 0.1),
    ]
    return {
        "probability": round(prob, 4),
        "prediction": int(prob >= 0.5),
        "band": band,
        "facts": [{"label": a, "value": b, "warn": bool(c)} for a, b, c in facts],
    }


def parse_form(form) -> dict:
    data, errors = {}, []
    for c in RAW_COLS:
        try:
            data[c] = float(form.get(c, ""))
        except ValueError:
            errors.append(c)
    if not errors:
        if data["LIMIT_BAL"] <= 0:
            errors.append("LIMIT_BAL")
        if not 18 <= data["AGE"] <= 100:
            errors.append("AGE")
    return data, errors


@app.route("/", methods=["GET", "POST"])
def predict():
    result, errors, values = None, [], SAMPLES["low"]
    if request.method == "POST":
        values, errors = parse_form(request.form)
        if errors:
            values = {**values, **{k: request.form.get(k, "") for k in errors}}
        else:
            result = predict_one(values)
    return render_template("predict.html", months=MONTHS, pay_status=PAY_STATUS,
                           values=values, errors=errors, result=result, summary=SUMMARY,
                           samples=SAMPLES, active="predict")


@app.route("/results")
def results():
    top = [{**t, "label": FEATURE_LABELS.get(t["feature"], t["feature"])} for t in SUMMARY["top_features"]]
    max_imp = max(t["importance"] for t in top)
    return render_template("results.html", summary=SUMMARY, top=top, max_imp=max_imp,
                           active="results")


@app.route("/charts/<path:name>")
def charts(name):
    if not name.endswith(".png"):
        abort(404)
    return send_from_directory(OUTPUT_DIR, name)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: POST the 23 raw fields, get the probability back."""
    payload = request.get_json(silent=True) or {}
    missing = [c for c in RAW_COLS if c not in payload]
    if missing:
        return jsonify({"error": "missing fields", "fields": missing}), 400
    return jsonify(predict_one(payload))


if __name__ == "__main__":
    app.run(debug=True)
