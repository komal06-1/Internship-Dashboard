# GStore Customer Revenue Prediction — Live Demo Dashboard

A runnable companion to [Pushkar-v/Kaggle--Google-Customer-Revenue-Prediction](https://github.com/Pushkar-v/Kaggle--Google-Customer-Revenue-Prediction),
built for an in-class presentation.

## Why synthetic data?

The real competition dataset is **24GB (train.csv) + 7GB (test.csv)** and
requires a Kaggle account/API token to download — not practical to demo live
in a classroom. Instead, `generate_data.py` creates a **synthetic dataset
with the exact same raw schema** as the real export (including the
JSON-nested `device`, `geoNetwork`, `totals`, `trafficSource` columns),
reproducing:

- the same extreme class imbalance (only a small % of visits convert)
- a hidden "engagement" signal driving hits/pageviews/time-on-site and
  purchase probability, so trained models recover the *same* important
  features (hits, pageviews, time on site, new-visitor status) that the
  original project found on the real data

Everything downstream — JSON flattening, the 13-window rolling aggregation,
undersampling, two-stage classification + regression — runs on this
synthetic data using the **same methodology** as the original project.

## Project structure

```
gstore-dashboard/
├── generate_data.py   # synthetic raw-visit data generator
├── pipeline.py         # flattening → rolling windows → undersampling → models
├── dashboard.py         # Streamlit app (the thing you present)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run dashboard.py
```

This opens a browser tab. On load, it generates ~25,000 synthetic visits,
runs the full pipeline, and trains XGBoost/Random Forest/Logistic
Regression (classification) and XGBoost/Random Forest/AdaBoost
(regression) **live** — typically a few seconds.

Use the sidebar to:
- change how many raw visits are simulated
- change the random seed (to show the pipeline is reproducible/robust)
- change the undersampling ratio
- click **"Re-run pipeline"** to regenerate everything on the spot — good
  for a live "watch it retrain" moment in your presentation

## Presenting it

Suggested flow through the tabs:
1. **Data & Pipeline** — show the raw JSON-nested schema, explain why
   revenue prediction needs customer-level aggregation, show the rolling
   window trick and the imbalance problem
2. **Classification** — Stage 1: predicting who will buy, why recall is
   the metric that matters here
3. **Regression** — Stage 2: predicting how much, for predicted buyers
4. **Feature Importance** — what actually drives revenue
5. **Insights** — the business takeaways, tying back to the original
   project's findings

## Standing on the real result

The original project ran this same methodology on the actual 24GB Kaggle
dataset and reported (see the [repo README](https://github.com/Pushkar-v/Kaggle--Google-Customer-Revenue-Prediction)):

| Model | Accuracy | Recall |
|---|---|---|
| XGBoost | 99.41% | 98.50% |
| Random Forest | 99.21% | 94.58% |
| SVM | 99.30% | 95.23% |
| Logistic Regression | 99.37% | 93.71% |

| Model | RMSE (Train) | RMSE (Test) |
|---|---|---|
| XGBoost | 1.1115 | 1.321 |
| Random Forest | 1.167 | 1.376 |
| AdaBoost | 1.326 | 1.370 |

Worth stating explicitly in your presentation: **this dashboard's numbers
won't match those exactly** — the data is synthetic and much smaller, so
this is a methodology demo, not a reproduction of the leaderboard result.
