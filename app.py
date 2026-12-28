import os
import csv
from datetime import datetime
from itertools import combinations, product
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Credit Risk Support Tool")

here = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_stuff():
    return joblib.load(os.path.join(here, "credit_model.pkl"))

bundle = load_stuff()
model_pipe = bundle["model"]
limit = bundle["threshold"]
feats = bundle["features"]

labels = {
    "checking": ("Checking account", {"A11": "below 0 DM", "A12": "0 to 200 DM", "A13": "200 DM or more", "A14": "no checking account"}),
    "history": ("Credit history", {"A30": "no credits / all paid", "A31": "all paid at this bank", "A32": "existing paid on time", "A33": "delays in the past", "A34": "critical account / credits elsewhere"}),
    "purpose": ("Purpose", {"A40": "new car", "A41": "used car", "A42": "furniture", "A43": "radio/TV", "A44": "appliances", "A45": "repairs", "A46": "education", "A48": "retraining", "A49": "business", "A410": "other"}),
    "savings": ("Savings", {"A61": "below 100 DM", "A62": "100 to 500 DM", "A63": "500 to 1000 DM", "A64": "1000 DM or more", "A65": "unknown / none"}),
    "job_years": ("Employed for", {"A71": "unemployed", "A72": "under 1 year", "A73": "1 to 4 years", "A74": "4 to 7 years", "A75": "7 years or more"}),
    "status_sex": ("Personal status and sex", {"A91": "male divorced/separated", "A92": "female divorced/separated/married", "A93": "male single", "A94": "male married/widowed", "A95": "female single"}),
    "guarantor": ("Other debtors", {"A101": "none", "A102": "co-applicant", "A103": "guarantor"}),
    "property": ("Property", {"A121": "real estate", "A122": "savings agreement / life insurance", "A123": "car or other", "A124": "unknown / none"}),
    "other_plans": ("Other instalment plans", {"A141": "bank", "A142": "stores", "A143": "none"}),
    "housing": ("Housing", {"A151": "rent", "A152": "own", "A153": "for free"}),
    "job": ("Job", {"A171": "unemployed / unskilled non-resident", "A172": "unskilled resident", "A173": "skilled", "A174": "management / self-employed"}),
    "telephone": ("Telephone", {"A191": "no", "A192": "yes"}),
    "foreign": ("Foreign worker", {"A201": "yes", "A202": "no"}),
    "duration": ("Duration (months)", None),
    "amount": ("Credit amount (DM)", None),
    "install_rate": ("Instalment rate (1 to 4)", None),
    "residence_years": ("Residence since (1 to 4)", None),
    "age": ("Age", None),
    "num_credits": ("Credits at this bank", None),
    "dependents": ("Dependents", None),
}

def get_shap(row):
    prep = model_pipe.named_steps["prep"]
    model = model_pipe.named_steps["model"]
    a = prep.transform(row)
    if isinstance(model, LogisticRegression):
        vals = shap.LinearExplainer(model, shap.maskers.Independent(prep.transform(bundle["background"]), max_samples=1000)).shap_values(a)
    else:
        vals = shap.TreeExplainer(model).shap_values(a)
        if isinstance(vals, list):
            vals = vals[1]
        elif vals.ndim == 3:
            vals = vals[:, :, 1]
    out = {f: 0.0 for f in feats}
    for i, col in enumerate(prep.get_feature_names_out()):
        short = col.split("__", 1)[1]
        if col.startswith("cat__"):
            short = short.rsplit("_", 1)[0]
        out[short] += vals[0][i]
    return pd.Series(out)

def find_counterfactual(row):
    old = row.iloc[0]
    options = {}
    options["amount"] = [int(old["amount"] * k) for k in [0.9, 0.8, 0.7, 0.6, 0.5]]
    options["duration"] = [d for d in [old["duration"] - 6, old["duration"] - 12, old["duration"] - 18] if d >= 6]
    ladder = {"checking": ["A11", "A12", "A13"], "savings": ["A61", "A62", "A63", "A64"]}
    for c, steps in ladder.items():
        if old[c] in steps:
            options[c] = steps[steps.index(old[c]) + 1:]
    if old["guarantor"] == "A101":
        options["guarantor"] = ["A103"]
    if old["other_plans"] in ["A141", "A142"]:
        options["other_plans"] = ["A143"]
    if old["install_rate"] > 1:
        options["install_rate"] = [old["install_rate"] - 1]
    keys = [k for k in options if len(options[k]) > 0]
    for size in [1, 2, 3, 4]:
        tries = []
        for group in combinations(keys, size):
            for values in product(*[options[k] for k in group]):
                if "install_rate" in group and "amount" not in group:
                    continue
                new = row.copy()
                effort = 0
                for k, v in zip(group, values):
                    new[k] = v
                    effort += (options[k].index(v) + 1) / len(options[k])
                if new["amount"].iloc[0] / new["duration"].iloc[0] > 1.25 * old["amount"] / old["duration"]:
                    continue
                tries.append((effort, new, group))
        if len(tries) == 0:
            continue
        probs = model_pipe.predict_proba(pd.concat([x[1] for x in tries]))[:, 1]
        good = [(tries[j][0], j) for j in range(len(tries)) if probs[j] < limit]
        if good:
            j = min(good)[1]
            return {k: (old[k], tries[j][1][k].iloc[0]) for k in tries[j][2]}, probs[j]
    return None, None

def show_value(f, v):
    options = labels[f][1]
    return options[v] if options else v

st.title("Credit Risk Decision Support")
st.warning("This tool supports a human decision and does not replace it. A trained officer must review every case. It was built for a course on old German data and must not be used for real lending.")

answers = {}
left, right = st.columns(2)
for n, f in enumerate(feats):
    box = left if n % 2 == 0 else right
    text, options = labels[f]
    if options:
        answers[f] = box.selectbox(text, list(options), format_func=options.get, index=None)
    else:
        low, high = bundle["ranges"][f]
        answers[f] = box.number_input(text, min_value=low, max_value=high, value=None, step=1)

if st.button("Assess applicant"):
    missing = [labels[f][0] for f in feats if answers[f] is None]
    if missing:
        st.error("Please fill in: " + ", ".join(missing))
        st.stop()
    row = pd.DataFrame([answers])[feats]
    prob = model_pipe.predict_proba(row)[0, 1]
    result = "Bad credit risk" if prob >= limit else "Good credit risk"
    st.subheader(result)
    st.metric("Model score for bad risk", f"{prob:.2f}")
    st.write(f"Scores of {limit:.2f} or more are flagged. The limit is low on purpose because missing a bad loan is treated as 5 times worse than rejecting a good one.")
    if abs(prob - limit) < 0.1:
        st.warning("Borderline case: the score is close to the limit, so small changes could flip it.")
    else:
        st.info("The score is not close to the limit, but it can still be wrong.")

    vals = get_shap(row)
    vals = vals.reindex(vals.abs().sort_values(ascending=False).index).head(8)
    for title, part in [("Factors raising risk", vals[vals > 0]), ("Factors lowering risk", vals[vals < 0])]:
        st.markdown(f"**{title}**")
        for f in part.index:
            st.write(f"- {labels[f][0]}: {show_value(f, answers[f])}")

    fig, ax = plt.subplots()
    flipped = vals.iloc[::-1]
    ax.barh([labels[f][0] for f in flipped.index], flipped.values, color=["red" if v > 0 else "green" for v in flipped.values])
    ax.set_xlabel("SHAP value (positive means more risk)")
    st.pyplot(fig)
    st.caption("SHAP describes how the model behaves. It does not show what causes someone to repay.")

    st.subheader("Counterfactual")
    if prob < limit:
        st.write("The applicant is not flagged, so no change is needed.")
    else:
        changes, new_prob = find_counterfactual(row)
        if changes is None:
            st.write("No realistic change was found within the allowed options. Send to manual review.")
        else:
            for f, (a, b) in changes.items():
                st.write(f"- {labels[f][0]}: {show_value(f, a)} → {show_value(f, b)}")
            st.write(f"New score would be {new_prob:.2f}. This is not a promise of approval.")

    path = os.path.join(here, "audit_log.csv")
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["time", "model_version", "score", "threshold", "result"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), bundle["version"], round(float(prob), 4), limit, result])

with st.expander("How this model is monitored"):
    st.write("Monthly: feature and score drift (PSI 0.10 warning, 0.25 human review) and the flagged rate. Every 3 months: group gaps. Every 6 months: recall and cost once real outcomes are known. Retraining only after human review.")
