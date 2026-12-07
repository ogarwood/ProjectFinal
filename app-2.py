import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Consumer Credit Risk", layout="wide")
st.title("Consumer Credit Risk Assessment")
st.caption("Batch underwriting screening | Educational demonstration")

with open(Path(__file__).with_name("model.pkl"), "rb") as f:
    package = pickle.load(f)

model = package["model"]
threshold = package["threshold"]
predictors = package["predictors"]
st.write(f"Model: {package['model_name']} | Default risk threshold: {threshold:.0%}")
st.info("Use synthetic data only. Predictions support review, not automatic lending decisions.")

template = pd.DataFrame([{
    "revenue": 85000, "dti_n": 15.2, "loan_amnt": 12000,
    "fico_n": 740, "emp_length": "10+ years",
    "home_ownership_n": "MORTGAGE"
}])[predictors]
st.download_button("Download CSV template", template.to_csv(index=False),
                   "applicant_template.csv", "text/csv")
uploaded = st.file_uploader("Upload applicant CSV", type=["csv"])
if uploaded is None:
    st.stop()

try:
    applicants = pd.read_csv(uploaded, keep_default_na=False)
except Exception:
    st.error("Unable to read the CSV file.")
    st.stop()

missing = [c for c in predictors if c not in applicants.columns]
if missing or applicants.empty:
    st.error("Missing required columns: " + ", ".join(missing) if missing else "The CSV has no applicants.")
    st.stop()

prepared = applicants[predictors].copy()
numeric = ["revenue", "dti_n", "loan_amnt", "fico_n"]
for col in numeric:
    raw = prepared[col].astype(str).str.strip()
    values = pd.to_numeric(raw, errors="coerce")
    if col == "dti_n":
        values = values.mask(values.eq(999) | raw.eq(""), package["dti_median"])
    invalid = ~np.isfinite(values) | (values < 0)
    if col in ["revenue", "loan_amnt"]:
        invalid |= values <= 0
    if col == "fico_n":
        invalid |= ~values.between(300, 850)
    if invalid.any():
        st.error(f"Invalid {col} in CSV data rows: " + ", ".join(map(str, (np.flatnonzero(invalid)+1)[:10])))
        st.stop()
    prepared[col] = values

for col, key in [("emp_length", "employment_categories"),
                 ("home_ownership_n", "homeownership_categories")]:
    prepared[col] = prepared[col].astype(str).str.strip()
    invalid = ~prepared[col].isin(package[key])
    if invalid.any():
        st.error(f"Invalid {col}. Allowed values: " + ", ".join(package[key]))
        st.stop()

encoded = pd.get_dummies(prepared, columns=package["categorical_features"], dtype=int)
encoded = encoded.reindex(columns=package["encoded_columns"], fill_value=0)
probabilities = model.predict_proba(encoded)[:, 1]
predictions = (probabilities >= threshold).astype(int)

results = applicants.copy()
results["Default_Probability"] = probabilities
results["Predicted_Default"] = predictions
results["Prediction"] = np.where(predictions == 1, "Default", "Non-default")
results["Recommendation"] = np.where(predictions == 1, "Flag for review", "Lower risk")

a, b, c = st.columns(3)
a.metric("Applicants assessed", len(results))
b.metric("Predicted non-default", int((predictions == 0).sum()))
c.metric("Predicted default", int(predictions.sum()))
st.subheader("Applicant results")
st.dataframe(results, hide_index=True, use_container_width=True,
             column_config={"Default_Probability": st.column_config.NumberColumn("Default probability (0–1)", format="%.4f")})
st.download_button("Download prediction results", results.to_csv(index=False),
                   "credit_risk_predictions.csv", "text/csv")
st.caption("Default predictions are risk classifications, not known outcomes. Financial assumptions and historical loan selection limit real-world applicability.")
