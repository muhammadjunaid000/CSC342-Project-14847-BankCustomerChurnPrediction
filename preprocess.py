"""Train-only preprocessing shared by the training pipeline and Streamlit."""
import numpy as np
import pandas as pd

NUMERIC = ["CreditScore","Age","Tenure","Balance","NumOfProducts","EstimatedSalary"]
FLAGS = ["HasCrCard","IsActiveMember"]
CATEGORICAL = ["Geography","Gender"]
FEATURES = NUMERIC + FLAGS + CATEGORICAL


def fit_preprocessing(frame):
    spec = {"numeric":{}, "flags":{}, "categories":{}, "feature_names":[]}
    for col in NUMERIC:
        values = pd.to_numeric(frame[col], errors="coerce")
        median = float(values.median())
        clean = values.fillna(median)
        spec["numeric"][col] = {"median":median,"mean":float(clean.mean()),"scale":float(clean.std(ddof=0)) or 1.0}
        spec["feature_names"].append(col)
    for col in FLAGS:
        spec["flags"][col] = int(frame[col].mode()[0])
        spec["feature_names"].append(col)
    for col in CATEGORICAL:
        mode = str(frame[col].dropna().mode()[0])
        levels = sorted(frame[col].dropna().astype(str).unique().tolist())
        spec["categories"][col] = {"mode":mode,"levels":levels}
        spec["feature_names"].extend([col+"="+level for level in levels])
    return spec


def transform(frame,spec):
    columns = []
    for col in NUMERIC:
        rule = spec["numeric"][col]
        values = pd.to_numeric(frame[col],errors="coerce").fillna(rule["median"])
        columns.append((values-rule["mean"])/rule["scale"])
    for col in FLAGS:
        columns.append(pd.to_numeric(frame[col],errors="coerce").fillna(spec["flags"][col]))
    for col in CATEGORICAL:
        rule = spec["categories"][col]
        values = frame[col].fillna(rule["mode"]).astype(str)
        for level in rule["levels"]:
            columns.append((values==level).astype(float))
    return np.column_stack(columns).astype("float32")
