# Fraud Detection Using Autoencoders

An end-to-end, unsupervised fraud anomaly detection project using a PyTorch autoencoder, Isolation Forest, and One-Class SVM.

## Methodology

The dataset is split into train (60%), calibration (20%), and held-out test (20%) partitions with random shuffle and no label-guided partitioning. `Class` is removed before fitting the scaler or any model. The autoencoder trains on a reproducible 50,000-row subset of the unlabeled training partition. The threshold is the 99.5th percentile of unlabeled calibration reconstruction errors. Labels are not used in model fitting or threshold selection; `Class` is used for descriptive EDA and final held-out evaluation.

An unlabeled training partition may contain a few fraudulent observations. This is a methodological limitation and is not described as confirmed normal-only training.

## Windows setup

```powers
cd C:\Users\mugilan\Desktop\cyber
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train and evaluate

```powers
python -m src.train --data "C:\Users\mugilan\Downloads\archive\creditcard.csv" --epochs 30
```

## Dashboard

```powers
python -m streamlit run app/dashboard.py
```

Dashboard sections are grouped into **Monitor** (Overview, Transactions, Investigate) and **Insights** (Model performance, Score a CSV). The monitoring queue supports status filters, search, sorting, and CSV export. Investigation includes a threshold sensitivity control that changes only the displayed what-if result, not saved evaluation metrics. CSV scoring accepts up to 300,000 rows (300 MB), processes 10,000 rows per batch, shows a limited preview, and downloads compact predictions with top contributing features.

If the dashboard reports an import error after code changes, stop the existing Streamlit process with `Ctrl+C` and rerun the command above from the project directory so Python reloads the updated modules.

## Tests

```powers
python -m pytest -q
```

## Project structure

- `src/`: preprocessing, training, thresholding, inference, evaluation, and baselines
- `app/dashboard.py`: Streamlit application
- `models/`: saved scaler, PyTorch weights, and threshold
- `reports/`: metrics, charts, and PDF report
- `data/raw/`: local copy of the source dataset

The dashboard loads existing artifacts and does not retrain when opened.

## Actual experimental results

| Model | Precision | Recall | F1-score | Fraud detected |
|---|---:|---:|---:|---:|
| PyTorch Autoencoder | 0.0490 | 0.1290 | 0.0710 | 12 / 93 |
| Isolation Forest | 0.1853 | 0.5161 | 0.2727 | 48 / 93 |
| One-Class SVM | 0.0618 | 0.7957 | 0.1147 | 74 / 93 |

The held-out test set contains 93 fraud observations. The selected autoencoder threshold is the 99.5th percentile of unlabeled calibration reconstruction errors. Metrics above are actual experimental results, not placeholders.

## Matched 0.5% calibration alert-budget experiment

| Model | Precision | Recall | F1-score | Fraud detected | Test alerts |
|---|---:|---:|---:|---:|---:|
| PyTorch Autoencoder | 0.0490 | 0.1290 | 0.0710 | 12 / 93 | 245 |
| Isolation Forest | 0.1825 | 0.5161 | 0.2697 | 48 / 93 | 263 |
| One-Class SVM | 0.1134 | 0.2903 | 0.1631 | 27 / 93 | 238 |

Each threshold was the 99.5th percentile of that model's unlabeled calibration scores. Labels were not used in threshold selection.
