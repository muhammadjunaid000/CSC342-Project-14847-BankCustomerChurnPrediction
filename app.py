"""Streamlit interface for the saved TensorFlow/Keras churn classifier."""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
import keras
import numpy as np
import pandas as pd
import streamlit as st
from preprocess import FEATURES, transform

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Bank Customer Churn Prediction",layout="wide")


@st.cache_resource
def resources():
    model=keras.models.load_model(ROOT/"models/trained_model.keras",compile=False)
    spec=json.loads((ROOT/"models/preprocessing.json").read_text())
    scores=json.loads((ROOT/"results/metrics.json").read_text())
    return model,spec,scores


def probability(record,model,spec):
    if set(record)!=set(FEATURES):
        raise ValueError("Supply all ten account fields.")
    for field,rule in spec["categories"].items():
        if record[field] not in rule["levels"]:
            raise ValueError(f"Select a supported value for {field}.")
    limits={"CreditScore":(300,900),"Age":(18,100),"Tenure":(0,10),"Balance":(0,1e8),
            "EstimatedSalary":(0,1e8),"NumOfProducts":(1,4),"HasCrCard":(0,1),"IsActiveMember":(0,1)}
    for field,(low,high) in limits.items():
        value=float(record[field])
        if not np.isfinite(value) or not low<=value<=high:
            raise ValueError(f"{field} must be between {low:g} and {high:g}.")
    values=transform(pd.DataFrame([record]),spec)
    return float(keras.ops.convert_to_numpy(model(values,training=False))[0,0])


st.caption("CSC-342(L)   /   ANN-02   /   MUHAMMAD JUNAID · 14847")
st.title("Bank Customer Churn Prediction")
st.write("Estimate whether a customer will leave using account activity, product holdings and demographic information.")
try:
    model,spec,scores=resources()
except (OSError,ValueError,KeyError) as exc:
    st.error("The saved model or its configuration could not be loaded. Check the models and results folders.")
    st.stop()
predict,performance=st.tabs(["Customer prediction","Model and evaluation"])

with predict:
    result=st.container()
    with st.form("customer"):
        st.subheader("Customer profile")
        a,b,c=st.columns(3)
        with a:
            credit=st.number_input("Credit score",300,900,650)
            age=st.number_input("Age in years",18,100,48)
            tenure=st.number_input("Years with the bank",0,10,5)
        with b:
            balance=st.number_input("Account balance",0.,1e8,72000.,step=1000.)
            salary=st.number_input("Estimated annual salary",0.,1e8,85000.,step=1000.)
            products=st.selectbox("Number of products",[1,2,3,4])
        with c:
            geo=st.selectbox("Geography",spec["categories"]["Geography"]["levels"])
            gender=st.selectbox("Gender",spec["categories"]["Gender"]["levels"])
            card=st.checkbox("Has a credit card",value=True)
            active=st.checkbox("Active member",value=False)
        submitted=st.form_submit_button("Estimate churn",type="primary")
    if submitted:
        record=dict(CreditScore=credit,Age=age,Tenure=tenure,Balance=balance,EstimatedSalary=salary,
                    NumOfProducts=products,Geography=geo,Gender=gender,HasCrCard=int(card),IsActiveMember=int(active))
        try:
            score=probability(record,model,spec)
            with result:
                left,right=st.columns([1,2])
                left.metric("Estimated churn score",f"{score:.1%}")
                right.markdown("**Predicted class**")
                right.write("Likely to exit" if score>=scores["threshold"] else "Likely to stay")
                st.caption(f"The validation-selected threshold is {scores['threshold']:.0%}. Scores at or above it are classified as exits.")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
with performance:
    st.subheader("Held-out test results")
    cols=st.columns(4)
    for box,key in zip(cols,["accuracy","precision","recall","f1"]):
        box.metric("F1-score" if key=="f1" else key.capitalize(),f"{scores['test'][key]:.1%}")
    st.write(f"Selected configuration: {scores['winner']}. The multilayer perceptron uses 13 encoded inputs, two ReLU layers (32 and 16 units), and one sigmoid output.")
    st.write("The Kaggle Churn Modelling dataset contains 10,000 labeled accounts. The training, validation and test partitions contain 7,000, 1,500 and 1,500 accounts. The target is Exited = 1.")
    c1,c2=st.columns([1,1])
    c1.image(str(ROOT/"results/confusion_matrix.png"),caption="Positive class: customer exited")
    c2.image(str(ROOT/"results/loss.png"),caption="Binary cross-entropy during training")
    st.caption("Source: Kaggle, Churn Modelling by Shruti Mechlearn.")
