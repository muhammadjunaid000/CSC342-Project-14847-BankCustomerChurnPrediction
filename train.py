"""Train both MLPs, select with validation data, evaluate the committed winner once."""
import os
os.environ.setdefault("KERAS_BACKEND","tensorflow")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
import argparse
import hashlib
import json
import time
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from preprocess import FEATURES, fit_preprocessing, transform

ROOT=Path(__file__).resolve().parent
SEED=14847
SAVED=ROOT/"models"
RESULTS=ROOT/"results"


def save_json(path, data):
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")


def metrics(y,p,cut):
    pred=(p>=cut).astype(int)
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
                auc=roc_auc_score(y,p),matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())


def model_for(width,dropout):
    layers=[keras.Input(shape=(width,)),keras.layers.Dense(32,activation="relu")]
    if dropout:
        layers.append(keras.layers.Dropout(dropout,seed=SEED))
    layers.extend([keras.layers.Dense(16,activation="relu"),keras.layers.Dense(1,activation="sigmoid")])
    model=keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),loss="binary_crossentropy",metrics=["accuracy"])
    return model


def plot_history(histories,measure):
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.3),sharey=True,layout="constrained")
    for ax,(name,history) in zip(axes,histories.items()):
        epochs=np.arange(1,len(history[measure])+1)
        ax.plot(epochs,history[measure],label="Train",color="#183D66")
        ax.plot(epochs,history["val_"+measure],label="Validation",color="#CB7026")
        ax.set(title=name,xlabel="Epoch",ylabel=measure.capitalize())
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(RESULTS/(measure+".png"),dpi=190); plt.close(fig)


def main(csv_path):
    SAVED.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    data=pd.read_csv(csv_path)
    raw_rows=len(data)
    data=data.drop_duplicates().copy()
    if data.CustomerId.duplicated().any():
        raise ValueError("Repeated customer IDs require a customer-group split.")
    data=data.dropna(subset=["Exited"])
    y=data.Exited.to_numpy(int); idx=np.arange(len(data))
    train,rest=train_test_split(idx,test_size=.30,random_state=SEED,stratify=y)
    val,test=train_test_split(rest,test_size=.50,random_state=SEED,stratify=y[rest])
    spec=fit_preprocessing(data.iloc[train]); save_json(SAVED/"preprocessing.json",spec)
    x=transform(data,spec)
    histories,configs,models={},[],{}
    for name,drop in (("Baseline",0.),("Dropout",.20)):
        keras.utils.set_random_seed(SEED)
        model=model_for(x.shape[1],drop)
        stop=keras.callbacks.EarlyStopping(monitor="val_loss",patience=8,restore_best_weights=True)
        start=time.perf_counter()
        history=model.fit(x[train],y[train],validation_data=(x[val],y[val]),epochs=80,
                          batch_size=128,verbose=0,callbacks=[stop]).history
        seconds=time.perf_counter()-start
        probs=np.asarray(model.predict(x[val],verbose=0)).ravel()
        cuts=np.round(np.arange(.20,.711,.01),2)
        threshold=float(max(cuts,key=lambda c:(f1_score(y[val],probs>=c),-abs(c-.5))))
        configs.append(dict(name=name,dropout=drop,threshold=threshold,parameters=model.count_params(),
                            epochs=len(history["loss"]),best_epoch=int(np.argmin(history["val_loss"])+1),
                            val_loss=float(min(history["val_loss"])),seconds=seconds,
                            **metrics(y[val],probs,threshold)))
        histories[name]=history; models[name]=model
        print(name,configs[-1],flush=True)
    best=max(configs,key=lambda s:(s["f1"],-s["val_loss"]))
    model=models[best["name"]]; model.save(SAVED/"trained_model.keras")
    recovered=keras.models.load_model(SAVED/"trained_model.keras",compile=False)
    prob=np.asarray(recovered.predict(x[test],verbose=0)).ravel()
    assert np.allclose(prob,np.asarray(model.predict(x[test],verbose=0)).ravel(),atol=1e-6)
    final=metrics(y[test],prob,best["threshold"])
    fig,ax=plt.subplots(figsize=(4.3,3.35),layout="constrained")
    cm=np.array(final["matrix"]); ax.imshow(cm,cmap="Blues")
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha="center",va="center",fontsize=17,color="white" if v>cm.max()/2 else "#162C43")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Stayed","Exited"],yticklabels=["Stayed","Exited"],xlabel="Predicted",ylabel="Observed")
    fig.savefig(RESULTS/"confusion_matrix.png",dpi=190); plt.close(fig)
    for metric in ("accuracy","loss"): plot_history(histories,metric)
    save_json(RESULTS/"history.json",histories)
    report=dict(winner=best["name"],threshold=best["threshold"],test=final,configs=configs,
                split={k:dict(rows=len(g),exits=int(y[g].sum())) for k,g in [("train",train),("validation",val),("test",test)]},
                raw_rows=raw_rows,columns=len(data.columns),exact_duplicates=int(raw_rows-len(data)),
                missing=int(data[FEATURES].isna().sum().sum()),exits=int(y.sum()),features=spec["feature_names"],
                kaggle_csv_sha256=hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
                examples=data.iloc[:3][FEATURES+["Exited"]].to_dict("records"))
    save_json(RESULTS/"metrics.json",report)
    print("Selected",best["name"],"test",final,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv",type=Path,default=ROOT/"dataset/Churn_Modelling.csv")
    main(parser.parse_args().csv)
