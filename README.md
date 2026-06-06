# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using
Logistic Regression. The interesting part isn't the model — it's dealing with the
extreme class imbalance, since only **0.17%** of the transactions are actually fraud.

## The problem

The dataset has 284,807 transactions and only 492 of them are fraud. With imbalance
that severe, accuracy is a useless metric — a model that labels everything "not fraud"
would already be 99.8% accurate while catching zero fraud. So the whole project is about
using the right techniques and the right metrics (precision, recall, ROC-AUC, PR-AUC).

## Approach

1. Explore the data and confirm how imbalanced it is
2. Scale `Amount` and split into train/test (stratified, scaler fit on train only)
3. Train a plain Logistic Regression baseline
4. Handle the imbalance two ways — `class_weight="balanced"` and SMOTE oversampling
5. Compare all three on the metrics that matter

## Results

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|------|---------|--------|
| Baseline LR | 0.829 | 0.643 | 0.724 | 0.955 | 0.743 |
| Weighted LR | 0.059 | 0.918 | 0.111 | 0.971 | 0.720 |
| SMOTE LR | 0.056 | 0.918 | 0.105 | 0.970 | 0.723 |

The baseline is precise but misses about a third of the frauds (recall 0.64). Adding
class weights or SMOTE pushes recall up to ~0.92 — it catches almost all fraud — but
precision drops hard because of false alarms. Which one is "best" depends on the
business tradeoff between missing fraud and annoying real customers, which you'd tune
using the decision threshold (see the precision-recall curve in the notebook).

## Dataset

Credit Card Fraud Detection dataset (ULB), available on Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The CSV is ~144 MB so it isn't committed here. Download it and put `creditcard.csv` in
the `data/` folder to run the notebook.

## Run it

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook notebooks/credit-card-fraud-detection.ipynb
```

## Structure

```
credit-card-fraud-detection/
├── notebooks/
│   └── credit-card-fraud-detection.ipynb
├── data/                # creditcard.csv goes here (not committed)
├── requirements.txt
└── README.md
```
