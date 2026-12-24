"""Build the simulated datasets and train the two machine-learning models."""

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score, top_k_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from utils.crops import CROP_PROFILES, YIELD_PROFILES

SEED = 42
RANGE_OFFSET = 0.05  # keeps the likely range sensible when yield is near zero
CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
YIELD_FEATURES = ["crop", "rainfall_mm", "temperature", "fertilizer_kg"]


def make_crop_data(rows_per_crop: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    frames = []
    for crop, p in CROP_PROFILES.items():
        def draw(key, digits, p=p):
            low, high = p[key]
            # Spread a little past the ideal range, as real fields do.
            return rng.normal((low + high) / 2, (high - low) / 4, rows_per_crop).round(digits)
        frames.append(pd.DataFrame({
            "N": draw("N", 0).clip(0), "P": draw("P", 0).clip(0), "K": draw("K", 0).clip(0),
            "temperature": draw("T", 1), "humidity": draw("H", 1).clip(5, 100),
            "ph": draw("ph", 2), "rainfall": draw("R", 1).clip(5), "label": crop,
        }))
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)


def true_yield(crop, rain, temp, fert):
    """Formula behind the simulated yield data, before noise."""
    p = YIELD_PROFILES[crop]
    return (p["max"]
            * np.exp(-(((rain - p["rain"]) / (0.75 * p["rain"])) ** 2))
            * np.exp(-(((temp - p["temp"]) / 12) ** 2))
            * (0.5 + 0.5 * (1 - np.exp(-fert / 100))))


def make_yield_data(rows: int = 8000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "crop": rng.choice(list(YIELD_PROFILES), rows),
        "rainfall_mm": rng.uniform(200, 2000, rows).round(0),
        "temperature": rng.uniform(12, 42, rows).round(1),
        "fertilizer_kg": rng.uniform(0, 400, rows).round(0),
    })
    clean = [true_yield(*r) for r in df.itertuples(index=False)]
    df["yield_tons_ha"] = (np.array(clean) * rng.normal(1, 0.10, rows)).clip(0).round(3)
    return df


def _to_log(share):
    return np.log(share + RANGE_OFFSET)


def _from_log(value):
    return np.exp(value) - RANGE_OFFSET


def _yield_model():
    # Water, heat and fertilizer multiply each other, so the log is easier to learn.
    encode = ColumnTransformer(
        [("crop", OneHotEncoder(handle_unknown="error", sparse_output=False), ["crop"])],
        remainder="passthrough")
    # More fertilizer never lowers the simulated yield, so the model may not either.
    never_down = [0] * len(YIELD_PROFILES) + [0, 0, 1]
    model = make_pipeline(encode, HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, min_samples_leaf=20, monotonic_cst=never_down, random_state=SEED))
    return TransformedTargetRegressor(model, func=_to_log, inverse_func=_from_log)


def _relative(df):
    """Yield as a share of the crop's maximum, so sugarcane does not dominate."""
    return df["yield_tons_ha"] / df["crop"].map(lambda c: YIELD_PROFILES[c]["max"])


def train_crop(df: pd.DataFrame):
    X, y = df[CROP_FEATURES], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=SEED, n_jobs=1)
    cv = cross_val_score(model, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "rows": len(df), "test_rows": len(X_te), "classes": int(y.nunique()),
        "accuracy": float(accuracy_score(y_te, pred)),
        "macro_f1": float(f1_score(y_te, pred, average="macro")),
        "top3_accuracy": float(top_k_accuracy_score(y_te, model.predict_proba(X_te), k=3, labels=model.classes_)),
        "cv_mean": float(cv.mean()), "cv_std": float(cv.std()),
        "baseline_accuracy": 1 / int(y.nunique()),
        "labels": model.classes_.tolist(),
        "confusion": confusion_matrix(y_te, pred, labels=model.classes_).tolist(),
        "importance": dict(zip(CROP_FEATURES, model.feature_importances_.round(4).tolist())),
    }
    return model, metrics


def train_yield(df: pd.DataFrame):
    X, y = df[YIELD_FEATURES], _relative(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    model = _yield_model()
    # Likely range: how far off the model was on rows it had not seen (5-fold).
    held_out = cross_val_predict(model, X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=SEED))
    error = (y_tr - held_out) / (np.clip(held_out, 0, None) + RANGE_OFFSET)
    spread = [float(q) for q in np.quantile(error, [0.1, 0.9])]
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    low, high = (pred + q * (np.clip(pred, 0, None) + RANGE_OFFSET) for q in spread)
    dummy = DummyRegressor().fit(X_tr, y_tr).predict(X_te)
    scale = X_te["crop"].map(lambda c: YIELD_PROFILES[c]["max"])
    abs_err = (abs(pred - y_te) * scale).groupby(X_te["crop"]).mean()
    metrics = {
        "rows": len(df), "test_rows": len(X_te), "r2": float(r2_score(y_te, pred)),
        "mae_share_of_max": float(mean_absolute_error(y_te, pred)),
        "baseline_mae_share_of_max": float(mean_absolute_error(y_te, dummy)),
        "range_coverage": float(((y_te >= low) & (y_te <= high)).mean()),
        "mae_by_crop": abs_err.round(3).to_dict(),
    }
    return {"model": model, "spread": spread}, metrics


def train_all(crop_df=None, yield_df=None) -> dict:
    crop_model, crop_metrics = train_crop(make_crop_data() if crop_df is None else crop_df)
    yield_models, yield_metrics = train_yield(make_yield_data() if yield_df is None else yield_df)
    return {"sklearn": sklearn.__version__, "crop": crop_model, "yield": yield_models,
            "metrics": {"crop": crop_metrics, "yield": yield_metrics}}
