"""Step 5: per-stop delivery delay-risk classifier.

For every stop in a planned route, predict P(late) from planning-time
features (slack, position in route, weather, courier skill ...). Used to flag
risky stops in the API / dashboard. (A risk-aware re-optimization was tried and
dropped: it was built on a faulty optimizer version, see README.)
"""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from data_gen import SHIFT_START, euclid, make_scenario, service_time
from eta_model import make_ml_eta
from evaluate import execute_arrivals
from vrp_scheduler import make_vrp_scheduler

RISK_FEATURES = ["slack", "pos", "route_len", "leg_km", "arr_hour",
                 "rain", "skill", "weight", "cum_min"]
RISK_PATH = "risk_model.joblib"


def plan_features(routes, couriers, rain, eta_fn):
    """One row per planned stop, using the planner's own ETA beliefs."""
    rows = []
    for c in couriers:
        route = routes[c["id"]]
        loc, t = c["start"], c.get("t0", SHIFT_START)
        t_start = t
        for i, p in enumerate(route):
            arr = t + eta_fn(loc, p["loc"], t, c, rain)
            rows.append({
                "parcel_id": p["id"], "courier_id": c["id"], "seq": i + 1,
                "planned_arrival": arr, "deadline": p["deadline"],
                "slack": p["deadline"] - arr, "pos": i, "route_len": len(route),
                "leg_km": euclid(loc, p["loc"]), "arr_hour": arr / 60.0,
                "rain": int(rain), "skill": c["skill"], "weight": p["weight"],
                "cum_min": arr - t_start,
            })
            t = arr + service_time(p["weight"])
            loc = p["loc"]
    return pd.DataFrame(rows)


def generate_risk_data(eta_model, n_scenarios=50, seed0=1000, time_limit=6, n_exec=5):
    """Plan many scenarios, execute each plan several times in the true world,
    and label every stop late / on-time. Eval scenarios use seeds 0-19, so
    these (1000+) never leak into the benchmark."""
    rng = np.random.default_rng(seed0)
    ml_eta = make_ml_eta(eta_model)
    sched = make_vrp_scheduler(eta_model, time_limit)
    frames = []
    for s in range(n_scenarios):
        sc = make_scenario(n_parcels=int(rng.integers(150, 201)), seed=seed0 + s)
        routes = sched(sc["parcels"], sc["couriers"], rain=sc["rain"])
        feats = plan_features(routes, sc["couriers"], sc["rain"], ml_eta)
        dl = feats.set_index("parcel_id")["deadline"]
        for r in range(n_exec):
            arr = execute_arrivals(routes, sc["couriers"], sc["rain"], seed=9000 + s * 10 + r)
            f = feats.copy()
            f["late"] = [int(arr[pid] > dl[pid]) for pid in f["parcel_id"]]
            f["group"] = s
            frames.append(f)
        print(f"  risk data: scenario {s+1}/{n_scenarios}", flush=True)
    return pd.concat(frames, ignore_index=True)


def _clf():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              min_child_samples=50, n_jobs=1, verbose=-1)


def train_risk(df):
    """Group-split by scenario (no leakage), report metrics, refit on all data."""
    tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=0)
                  .split(df, groups=df["group"]))
    clf = _clf().fit(df.iloc[tr][RISK_FEATURES], df.iloc[tr]["late"])
    te_df = df.iloc[te]
    p = clf.predict_proba(te_df[RISK_FEATURES])[:, 1]
    y = te_df["late"].values
    bins = pd.cut(p, [0, .02, .05, .1, .2, .4, 1.0], include_lowest=True)
    calib = (pd.DataFrame({"bin": bins, "pred": p, "actual": y})
             .groupby("bin", observed=True).agg(n=("actual", "size"),
                                                  predicted=("pred", "mean"),
                                                  actual=("actual", "mean")).round(3))
    report = {
        "late_rate": float(y.mean()),
        "AUC_lgbm": roc_auc_score(y, p),
        "AUC_slack_only": roc_auc_score(y, -te_df["slack"]),
        "brier": brier_score_loss(y, p),
        "brier_constant": brier_score_loss(y, np.full(len(y), y.mean())),
        "calibration": calib,
    }
    final = _clf().fit(df[RISK_FEATURES], df["late"])
    joblib.dump(final, RISK_PATH)
    return final, report
