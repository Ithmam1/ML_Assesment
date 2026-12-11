from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import VotingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RPM_LOW, RPM_HIGH = 1.2, 3.5

NUMERIC = [
    "distance", "log_distance", "weight_abs", "weight_missing",
    "market_index", "market_missing", "pickup_lat", "pickup_lon", "delivery_lat",
    "delivery_lon", "lat_diff", "lon_diff", "haversine", "bearing_sin",
    "bearing_cos", "doy_sin", "doy_cos", "month", "day_of_week",
    "is_weekend", "weight_per_mile",
]
CATEGORICAL = ["equipment"]


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["log_distance"] = np.log(d["distance"])
    d["weight_missing"] = d["weight"].isna().astype(float)
    d["weight_abs"] = d["weight"].abs()          # sign-flip corruption repair
    d["market_missing"] = d["market_index"].isna().astype(float)
    d["quote_dev"] = (d["quote_signal"] - 2.0).abs()
    d["quote_dev_sq"] = d["quote_dev"] ** 2
    d["lat_diff"] = d["delivery_lat"] - d["pickup_lat"]
    d["lon_diff"] = d["delivery_lon"] - d["pickup_lon"]
    d["haversine"] = haversine_miles(d["pickup_lat"], d["pickup_lon"],
                                     d["delivery_lat"], d["delivery_lon"])
    bearing = np.arctan2(d["lon_diff"], d["lat_diff"])
    d["bearing_sin"], d["bearing_cos"] = np.sin(bearing), np.cos(bearing)
    doy = d["date"].dt.day_of_year
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    d["month"] = d["date"].dt.month
    d["day_of_week"] = d["date"].dt.day_of_week
    d["is_weekend"] = (d["day_of_week"] >= 5).astype(float)
    d["weight_per_mile"] = d["weight_abs"] / d["distance"]
    return d


def clean_training(df: pd.DataFrame) -> pd.DataFrame:
    rpm = df["posted_rate"] / df["distance"]
    return df[rpm.between(RPM_LOW, RPM_HIGH)].copy()


def make_pipeline(model, scale_numeric: bool = False) -> Pipeline:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def models() -> dict:
    return {
        "Ridge (log rpm)": make_pipeline(Ridge(alpha=10.0), scale_numeric=True),
        "RandomForest": make_pipeline(RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        "ExtraTrees": make_pipeline(ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        "HistGradientBoosting": make_pipeline(HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=0.5, random_state=42)),
        "HistGB (abs. error)": make_pipeline(HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=500,
            max_leaf_nodes=31, min_samples_leaf=20, random_state=42)),
        "Ensemble HGB+ExtraTrees": VotingRegressor([
            ("hgb", make_pipeline(HistGradientBoostingRegressor(
                learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.5, random_state=42))),
            ("et", make_pipeline(ExtraTreesRegressor(
                n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42))),
        ]),
    }


def metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAPE_%": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }


def fit_predict(model, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    y = np.log(train["posted_rate"] / train["distance"])
    model.fit(train[NUMERIC + CATEGORICAL], y)
    return np.exp(model.predict(test[NUMERIC + CATEGORICAL])) * test["distance"].to_numpy()


def evaluate(train_all: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Temporal holdout comparison; returns (results, best model name)."""
    folds = [
        ("Jan-Jun -> Jul-Aug", "2025-07-01", "2025-09-01"),
        ("Jan-Jul -> Aug (quote-neutral, like Nov-Dec)", "2025-08-01", "2025-09-01"),
        ("Jan-Aug -> Sep-Oct", "2025-09-01", "2025-11-01"),
    ]
    rows = []
    for fold_name, start, end in folds:
        tr = clean_training(train_all[train_all["date"] < start])
        te = train_all[(train_all["date"] >= start) & (train_all["date"] < end)]
        te_clean = clean_training(te)
        # Baseline: training median rate/mile for every load.
        base = np.median(tr["posted_rate"] / tr["distance"]) * te_clean["distance"]
        rows.append({"fold": fold_name, "model": "Median $/mile baseline",
                     **metrics(te_clean["posted_rate"], base)})
        for name, model in models().items():
            y = np.log(tr["posted_rate"] / tr["distance"])
            model.fit(tr[NUMERIC + CATEGORICAL], y)
            pred = np.exp(model.predict(te_clean[NUMERIC + CATEGORICAL])) * te_clean["distance"].to_numpy()
            rows.append({"fold": fold_name, "model": name,
                         **metrics(te_clean["posted_rate"], pred)})
            if fold_name.startswith("Jan-Aug"):
                pred_all = np.exp(model.predict(te[NUMERIC + CATEGORICAL])) * te["distance"].to_numpy()
                rows.append({"fold": fold_name + " (raw, incl. outliers)",
                             "model": name, **metrics(te["posted_rate"], pred_all)})
    results = pd.DataFrame(rows)
    clean_folds = results[~results["fold"].str.contains("raw")]
    mean_mae = clean_folds.groupby("model")["MAE"].mean()
    best = mean_mae.idxmin()
    return results, str(best)


def december_frame(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    coords = {}
    for city in ["Lexington", "Fort Wayne"]:
        row = train[train["pickup"] == city].iloc[0]
        coords[city] = (row["pickup_lat"], row["pickup_lon"])
    dec["pickup_lat"], dec["pickup_lon"] = coords["Lexington"]
    dec["delivery_lat"], dec["delivery_lon"] = coords["Fort Wayne"]
    # December market level from provided validation *features* (no labels);
    # neutral quote_signal at the training median.
    dec_market = validation.loc[validation["date"].dt.month == 12, "market_index"].mean()
    dec["market_index"] = float(dec_market)
    dec["quote_signal"] = float(train["quote_signal"].median())
    return add_features(dec)


def main() -> None:
    train = add_features(pd.read_csv(DATA / "train_test.csv"))
    validation = add_features(pd.read_csv(DATA / "validation.csv"))

    results, best_name = evaluate(train)
    print(results.round(3).to_string(index=False))
    print(f"\nBest by mean MAE across temporal folds: {best_name}")
    results.to_csv(ROOT / "validation_results.csv", index=False)

    final = models()[best_name]
    clean = clean_training(train)
    y = np.log(clean["posted_rate"] / clean["distance"])
    final.fit(clean[NUMERIC + CATEGORICAL], y)

    pred = np.exp(final.predict(validation[NUMERIC + CATEGORICAL])) * validation["distance"].to_numpy()
    out = pd.DataFrame({"load_id": validation["load_id"],
                        "predicted_rate": np.round(pred, 2)})
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = template[["load_id"]].merge(out, on="load_id", how="left")
    assert len(out) == 12_000 and out["predicted_rate"].notna().all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec = december_frame(train, validation)
    dec_pred = np.exp(final.predict(dec[NUMERIC + CATEGORICAL])) * dec["distance"].to_numpy()
    dec_out = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec_out["predicted_rate"] = np.round(dec_pred, 2)
    dec_out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"December predictions: min ${dec_pred.min():.2f}, "
          f"max ${dec_pred.max():.2f}, mean ${dec_pred.mean():.2f}")
    print(f"Validation predictions: mean ${pred.mean():.2f}, "
          f"median ${np.median(pred):.2f}, range ${pred.min():.2f}-${pred.max():.2f}")
    (ROOT / "run_summary.json").write_text(json.dumps(
        {"best_model": best_name,
         "december_min": float(dec_pred.min()), "december_max": float(dec_pred.max()),
         "december_mean": float(dec_pred.mean())}, indent=2))


if __name__ == "__main__":
    main()
