"""LightGBM travel-time (ETA) model: train, evaluate, and expose an eta_fn."""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from data_gen import make_history, euclid
from scheduler import naive_eta

FEATURES = ["dist_km", "hour", "rain", "skill", "dx", "dy"]
MODEL_PATH = "eta_model.joblib"


def train(history=None):
    df = history if history is not None else make_history()
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FEATURES], df["travel_min"], test_size=0.2, random_state=42)
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05,
                              num_leaves=31, n_jobs=1, verbose=-1)
    model.fit(X_tr, y_tr)

    # Naive formula evaluated on the same test rows
    naive_pred = X_te["dist_km"] / 30.0 * 60.0
    report = {
        "naive_MAE_min": mean_absolute_error(y_te, naive_pred),
        "lgbm_MAE_min": mean_absolute_error(y_te, model.predict(X_te)),
    }
    joblib.dump(model, MODEL_PATH)
    return model, report, {f: int(v) for f, v in zip(FEATURES, model.feature_importances_)}


def make_ml_eta(model):
    """Return an eta_fn with the same signature the schedulers expect."""
    def ml_eta(a, b, t, courier, rain):
        x = pd.DataFrame([{
            "dist_km": euclid(a, b), "hour": t / 60.0, "rain": int(rain),
            "skill": courier["skill"],
            "dx": abs(a[0] - b[0]), "dy": abs(a[1] - b[1]),
        }])[FEATURES]
        return float(model.predict(x)[0])
    return ml_eta


def eta_matrix(model, locs, dep_times, skill, rain):
    """Batch-predict an NxN travel-time matrix (minutes) in one model call.

    locs: Nx2 array of coordinates; dep_times: length-N departure times (min)
    for each *origin* node; skill: courier speed multiplier.
    """
    locs = np.asarray(locs, dtype=float)
    dep = np.asarray(dep_times, dtype=float)
    n = len(locs)
    dx = np.abs(locs[:, None, 0] - locs[None, :, 0])
    dy = np.abs(locs[:, None, 1] - locs[None, :, 1])
    X = pd.DataFrame({
        "dist_km": np.hypot(dx, dy).ravel(),
        "hour": np.repeat(dep / 60.0, n),
        "rain": int(rain),
        "skill": skill,
        "dx": dx.ravel(),
        "dy": dy.ravel(),
    })[FEATURES]
    return model.predict(X).reshape(n, n)
