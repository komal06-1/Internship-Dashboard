"""
pipeline.py
-----------
Reproduces the methodology from the original repo end-to-end on the
synthetic dataset:

  1. Flatten JSON columns (device, geoNetwork, totals, trafficSource)
  2. Build a rolling 5.5-month window over the visit data (13 windows,
     Aug'16 - Jan'18, matching the original) and aggregate visits to
     customer level within each window
  3. Undersample the majority (non-purchasing) class
  4. Stage 1: classification - will this customer purchase? (recall-focused)
  5. Stage 2: regression - how much revenue, for predicted purchasers?
  6. Return everything the dashboard needs as plain dicts / DataFrames

Every function is cheap enough to re-run live inside Streamlit.
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from generate_data import generate_raw_visits

JSON_COLUMNS = ["device", "geoNetwork", "totals", "trafficSource"]
TOP_K_CATEGORIES = 5


# ---------------------------------------------------------------------
# Step 1: flatten
# ---------------------------------------------------------------------
def flatten_json_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in JSON_COLUMNS:
        parsed = df[col].apply(json.loads).apply(pd.Series)
        parsed.columns = [f"{col}.{c}" for c in parsed.columns]
        df = df.drop(columns=[col]).join(parsed)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df["totals.transactionRevenue"] = (
        pd.to_numeric(df["totals.transactionRevenue"], errors="coerce").fillna(0) / 1_000_000
    )
    for c in ["totals.hits", "totals.pageviews", "totals.timeOnSite", "totals.bounces", "totals.newVisits"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


# ---------------------------------------------------------------------
# Step 2: rolling window aggregation to customer level
# ---------------------------------------------------------------------
def build_rolling_windows(df: pd.DataFrame, window_months: float = 5.5, n_windows: int = 13):
    """Slide a 5.5-month window across the date range, aggregate visits
    to customer level within each window, and stack the windows. This is
    what turns a handful of transactions into enough training examples,
    exactly as described in the original project."""
    start = df["date"].min()
    step = pd.DateOffset(months=1)
    window_len = pd.DateOffset(months=int(window_months), days=int((window_months % 1) * 30))

    frames = []
    for i in range(n_windows):
        w_start = start + i * step
        w_end = w_start + window_len
        chunk = df[(df["date"] >= w_start) & (df["date"] < w_end)]
        if chunk.empty:
            continue
        agg = aggregate_to_customer(chunk)
        agg["window_id"] = i
        frames.append(agg)
    stacked = pd.concat(frames, ignore_index=True) if frames else aggregate_to_customer(df.iloc[0:0])
    return stacked


def _top_category_mode(series: pd.Series) -> str:
    return series.mode().iat[0] if not series.mode().empty else "Other"


def aggregate_to_customer(chunk: pd.DataFrame) -> pd.DataFrame:
    if chunk.empty:
        cols = ["fullVisitorId", "hits", "pageviews", "timeOnSite", "bounces", "newVisits",
                "visitNumber", "channelGrouping", "device.browser", "device.operatingSystem",
                "device.deviceCategory", "geoNetwork.country", "trafficSource.source",
                "trafficSource.medium", "revenue", "purchased"]
        return pd.DataFrame(columns=cols)

    grouped = chunk.groupby("fullVisitorId")
    out = grouped.agg(
        hits=("totals.hits", "sum"),
        pageviews=("totals.pageviews", "sum"),
        timeOnSite=("totals.timeOnSite", "sum"),
        bounces=("totals.bounces", "sum"),
        newVisits=("totals.newVisits", "max"),
        visitNumber=("visitNumber", "max"),
        revenue=("totals.transactionRevenue", "sum"),
        channelGrouping=("channelGrouping", _top_category_mode),
        browser=("device.browser", _top_category_mode),
        operatingSystem=("device.operatingSystem", _top_category_mode),
        deviceCategory=("device.deviceCategory", _top_category_mode),
        country=("geoNetwork.country", _top_category_mode),
        source=("trafficSource.source", _top_category_mode),
        medium=("trafficSource.medium", _top_category_mode),
    ).reset_index()
    out["purchased"] = (out["revenue"] > 0).astype(int)
    return out


# ---------------------------------------------------------------------
# Step 3: undersample majority class
# ---------------------------------------------------------------------
def undersample(df: pd.DataFrame, seed: int, negative_ratio: int = 8) -> pd.DataFrame:
    """Keep every purchasing customer-window and randomly sample
    `negative_ratio`x as many non-purchasers (mirrors the original
    repo's undersampling of the huge non-transaction majority)."""
    pos = df[df["purchased"] == 1]
    neg = df[df["purchased"] == 0]
    n_neg = min(len(neg), len(pos) * negative_ratio) if len(pos) > 0 else min(len(neg), 2000)
    neg_sample = neg.sample(n=n_neg, random_state=seed) if n_neg > 0 else neg
    return pd.concat([pos, neg_sample], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------
# Step 4: feature encoding
# ---------------------------------------------------------------------
CATEGORICAL_COLS = ["channelGrouping", "browser", "operatingSystem", "deviceCategory", "country", "source", "medium"]
NUMERIC_COLS = ["hits", "pageviews", "timeOnSite", "bounces", "newVisits", "visitNumber"]


def encode_features(df: pd.DataFrame):
    df = df.copy()
    for col in CATEGORICAL_COLS:
        top = df[col].value_counts().nlargest(TOP_K_CATEGORIES).index
        df[col] = df[col].where(df[col].isin(top), other="Other")
    encoded = pd.get_dummies(df[CATEGORICAL_COLS], prefix=CATEGORICAL_COLS)
    X = pd.concat([df[NUMERIC_COLS].reset_index(drop=True), encoded.reset_index(drop=True)], axis=1)
    return X


# ---------------------------------------------------------------------
# Step 5 & 6: two-stage modeling
# ---------------------------------------------------------------------
@dataclass
class PipelineResult:
    raw_visits: pd.DataFrame
    flattened: pd.DataFrame
    windowed: pd.DataFrame
    modeling_set: pd.DataFrame
    X_columns: list
    classification_metrics: pd.DataFrame
    regression_metrics: pd.DataFrame
    feature_importance: pd.DataFrame
    reg_predictions: pd.DataFrame
    stats: dict = field(default_factory=dict)


def run_pipeline(n_visits: int = 25_000, seed: int = 42, negative_ratio: int = 8) -> PipelineResult:
    raw = generate_raw_visits(n_visits=n_visits, seed=seed)
    flat = flatten_json_columns(raw)
    windowed = build_rolling_windows(flat)

    stats = {
        "n_raw_visits": len(raw),
        "n_unique_customers": raw["fullVisitorId"].nunique(),
        "n_windowed_rows": len(windowed),
        "n_windowed_purchases": int(windowed["purchased"].sum()),
        "windowed_purchase_rate": float(windowed["purchased"].mean()) if len(windowed) else 0.0,
    }

    modeling_set = undersample(windowed, seed=seed, negative_ratio=negative_ratio)
    stats["n_modeling_rows"] = len(modeling_set)
    stats["modeling_purchase_rate"] = float(modeling_set["purchased"].mean()) if len(modeling_set) else 0.0

    X = encode_features(modeling_set)
    y_class = modeling_set["purchased"].values
    y_revenue = np.log1p(modeling_set["revenue"].values)

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_revenue, test_size=0.25, random_state=seed, stratify=y_class
    )

    # ---- Stage 1: classification ----
    classifiers = {
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            eval_metric="logloss", random_state=seed, n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }

    class_rows = []
    fitted_classifiers = {}
    for name, clf in classifiers.items():
        clf.fit(X_train, yc_train)
        pred = clf.predict(X_test)
        class_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(yc_test, pred),
            "Recall": recall_score(yc_test, pred, zero_division=0),
        })
        fitted_classifiers[name] = clf
    classification_metrics = pd.DataFrame(class_rows).sort_values("Recall", ascending=False).reset_index(drop=True)

    best_clf_name = classification_metrics.iloc[0]["Model"]
    best_clf = fitted_classifiers[best_clf_name]
    predicted_buyer_mask_test = best_clf.predict(X_test).astype(bool)

    # ---- Stage 2: regression, trained on actual purchasers, evaluated on predicted purchasers ----
    train_buyer_mask = yc_train.astype(bool)
    X_train_buy, yr_train_buy = X_train[train_buyer_mask], yr_train[train_buyer_mask]

    # guard against too few positive examples in a very small demo run
    if len(yr_train_buy) < 10:
        X_train_buy, yr_train_buy = X_train, yr_train

    regressors = {
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=seed, n_jobs=-1),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1),
        "AdaBoost": AdaBoostRegressor(n_estimators=100, random_state=seed),
    }

    X_test_eval = X_test[predicted_buyer_mask_test] if predicted_buyer_mask_test.sum() > 0 else X_test
    yr_test_eval = yr_test[predicted_buyer_mask_test] if predicted_buyer_mask_test.sum() > 0 else yr_test

    reg_rows = []
    fitted_regressors = {}
    for name, reg in regressors.items():
        reg.fit(X_train_buy, yr_train_buy)
        train_pred = reg.predict(X_train_buy)
        test_pred = reg.predict(X_test_eval) if len(X_test_eval) else np.array([])
        rmse_train = mean_squared_error(yr_train_buy, train_pred) ** 0.5
        rmse_test = mean_squared_error(yr_test_eval, test_pred) ** 0.5 if len(test_pred) else float("nan")
        reg_rows.append({"Model": name, "RMSE (Train)": rmse_train, "RMSE (Test)": rmse_test})
        fitted_regressors[name] = reg
    regression_metrics = pd.DataFrame(reg_rows).sort_values("RMSE (Test)").reset_index(drop=True)

    best_reg_name = regression_metrics.iloc[0]["Model"]
    best_reg = fitted_regressors[best_reg_name]

    # feature importance from best regressor (XGBoost by design in the original repo)
    xgb_reg = fitted_regressors["XGBoost"]
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": xgb_reg.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    # actual vs predicted revenue for predicted purchasers in the test set
    final_pred = best_reg.predict(X_test_eval) if len(X_test_eval) else np.array([])
    reg_predictions = pd.DataFrame({
        "actual_log_revenue": yr_test_eval,
        "predicted_log_revenue": final_pred,
    })

    stats["best_classifier"] = best_clf_name
    stats["best_regressor"] = best_reg_name

    return PipelineResult(
        raw_visits=raw,
        flattened=flat,
        windowed=windowed,
        modeling_set=modeling_set,
        X_columns=list(X.columns),
        classification_metrics=classification_metrics,
        regression_metrics=regression_metrics,
        feature_importance=importance,
        reg_predictions=reg_predictions,
        stats=stats,
    )


if __name__ == "__main__":
    result = run_pipeline(25_000)
    print(result.stats)
    print(result.classification_metrics)
    print(result.regression_metrics)
    print(result.feature_importance.head(10))
