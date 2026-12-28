# Bank Customer Churn Prediction

**MUHAMMAD JUNAID · 14847 · ANN-02 · CSC-342(L), BS Artificial Intelligence**

A bank may use a churn estimate to prioritize retention outreach. This project predicts the dataset's binary `Exited` label from ten account and demographic attributes. The Streamlit form transforms a profile with the training-set preprocessing rules, loads the saved Keras network, and computes a fresh score when the form is submitted.

[GitHub repository](https://github.com/muhammadjunaid000/CSC342-Project-14847-BankCustomerChurnPrediction)

[Open the live Bank Customer Churn Prediction app](https://csc342-14847-bank-churn.streamlit.app/)

Streamlit Community Cloud runs `app.py` on Python 3.11 from the `main` branch of the [deployment fork](https://github.com/Muhammad-Junaid765/CSC342-Project-14847-BankCustomerChurnPrediction). Submitting the default customer profile on the public app returned a 64.7% churn score and the class **Likely to exit** at the 28% cutoff.

## Data and method

Download **Churn_Modelling.csv** from [Shruti Mechlearn's Churn Modelling dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) only if retraining. The ten predictors cover credit score, age, tenure, balance, product count, salary, credit card status, active membership, geography and gender. Row number, customer ID and surname are excluded. Seed 14847 gives a customer-level stratified split of 7,000 training, 1,500 validation and 1,500 test observations.

Preprocessing uses training medians for numeric fields, modes for binary/categorical fields, standardization of six numeric fields, and one-hot encoding of geography and gender. Both models use 13 inputs, 32 and 16 ReLU units, a sigmoid output, Adam (0.001) and binary cross-entropy. Training uses batches of 128 and early stopping with validation-loss patience 8. The second model drops 20% of the first hidden layer during training.

## Results

| Configuration | Best epoch | Validation loss | Selected cutoff | Validation F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 32 | 0.3543 | 0.27 | 0.5997 |
| Dropout 0.20 | 30 | 0.3496 | 0.28 | 0.6154 |

Validation F1 determined the selected model and its cutoff. On the held-out test set, the dropout model achieved **83.87% accuracy, 59.29% precision, 65.90% recall and 62.42% F1**. The positive class is exit. It caught 201 of 305 exits, missed 104 and incorrectly flagged 138 customers who stayed. The score is a model estimate for the dataset population. The data do not establish a prediction horizon or the effect of contacting a customer.

## Run the application

Use Python 3.11 for Community Cloud. The training run used Python 3.10 with TensorFlow 2.20 and Keras 3.10. From the project root:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Set customer fields, choose **Estimate churn**, and open **Model and evaluation** to inspect the held-out results. The saved model and preprocessing rules are included.

## Reproduce training

Extract the source CSV to `dataset/Churn_Modelling.csv`, then run:

```sh
python train.py --csv dataset/Churn_Modelling.csv
```

The training script fits both configurations, restores the lowest-validation-loss weights, sweeps cutoffs from 0.20 to 0.71 in steps of 0.01 on validation data, and evaluates the winning configuration on the test set. Hardware and TensorFlow builds may introduce small numerical differences. Retraining replaces the model and results.

## Project files

- `app.py` and `preprocess.py` implement the interface and shared feature transformation.
- `models/` contains the trained Keras model and its preprocessing configuration.
- `results/` contains training histories, split counts, metrics and graphs.
- `screenshots/` shows the running prediction form and evaluation view.
- `Project_Report.pdf` documents the experiments and limitations.

![Prediction screen](screenshots/application.png)

![Evaluation screen](screenshots/evaluation.png)
