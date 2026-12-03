"""Scheduling engine shared by the API: loads models, runs a method, builds a
rich response (planned arrivals, slack, late-risk per stop, KPIs)."""
import os
import time

import joblib
import numpy as np

from data_gen import DETOUR, euclid, make_scenario, service_time
from eta_model import MODEL_PATH, make_ml_eta, train
from evaluate import simulate
from risk_model import RISK_FEATURES, RISK_PATH, plan_features
from scheduler import greedy_edf, naive_eta
from vrp_scheduler import make_vrp_scheduler

METHODS = ["greedy_naive", "greedy_ml", "vrp"]
HIGH_RISK = 0.2


class Engine:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("ETA model not found - training it now ...")
            train()
        self.eta = joblib.load(MODEL_PATH)
        self.ml_eta = make_ml_eta(self.eta)
        self.risk = joblib.load(RISK_PATH) if os.path.exists(RISK_PATH) else None

    @property
    def methods(self):
        return METHODS

    def schedule(self, parcels, couriers, rain=False, method="vrp",
                 time_limit=8, simulate_true=True):
        if method not in self.methods:
            raise ValueError(f"method '{method}' unavailable; choose from {self.methods}")
        t_begin = time.time()
        plan_eta = self.ml_eta
        if method == "greedy_naive":
            routes = greedy_edf(parcels, couriers, eta_fn=naive_eta, rain=rain)
            plan_eta = naive_eta
        elif method == "greedy_ml":
            routes = greedy_edf(parcels, couriers, eta_fn=self.ml_eta, rain=rain)
        else:
            routes = make_vrp_scheduler(self.eta, time_limit)(parcels, couriers, rain=rain)
        solve_s = time.time() - t_begin

        plan = plan_features(routes, couriers, rain, plan_eta)
        risk = {}
        if self.risk is not None and len(plan):
            rf = plan if plan_eta is self.ml_eta else plan_features(routes, couriers, rain, self.ml_eta)
            rf = rf.assign(risk=self.risk.predict_proba(rf[RISK_FEATURES])[:, 1])
            risk = dict(zip(rf["parcel_id"], rf["risk"]))
        by_pid = {p["id"]: p for p in parcels}

        routes_out, planned_km = [], 0.0
        for c in couriers:
            stops, loc = [], c["start"]
            rows = plan[plan["courier_id"] == c["id"]].sort_values("seq")
            for r in rows.itertuples():
                p = by_pid[r.parcel_id]
                planned_km += euclid(loc, p["loc"]) * DETOUR
                loc = p["loc"]
                stops.append({
                    "parcel_id": r.parcel_id, "seq": int(r.seq),
                    "x": float(p["loc"][0]), "y": float(p["loc"][1]),
                    "planned_arrival": float(r.planned_arrival),
                    "deadline": float(r.deadline), "slack": float(r.slack),
                    "service_min": float(service_time(p["weight"])),
                    "risk": float(risk[r.parcel_id]) if r.parcel_id in risk else None,
                })
            routes_out.append({"courier_id": c["id"], "n_stops": len(stops), "stops": stops})

        risks = list(risk.values())
        summary = {
            "method": method, "n_parcels": len(parcels), "n_couriers": len(couriers),
            "solve_seconds": round(solve_s, 2),
            "planned_on_time_pct": round(100 * float((plan["slack"] >= 0).mean()), 2) if len(plan) else 100.0,
            "planned_km": round(planned_km, 1),
            "n_high_risk": int(sum(r >= HIGH_RISK for r in risks)) if risks else None,
            "mean_risk": round(float(np.mean(risks)), 4) if risks else None,
        }
        true_world = None
        if simulate_true:
            runs = [simulate(routes, couriers, rain, seed=s) for s in range(20)]
            true_world = {k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0]}
        return {"summary": summary, "true_world": true_world, "routes": routes_out}


def demo_scenario(seed=0, n_parcels=180, n_couriers=8):
    sc = make_scenario(n_parcels=n_parcels, n_couriers=n_couriers, seed=seed)
    return {
        "rain": sc["rain"],
        "parcels": [{"id": p["id"], "x": p["loc"][0], "y": p["loc"][1],
                     "weight": p["weight"], "deadline": p["deadline"]} for p in sc["parcels"]],
        "couriers": [{"id": c["id"], "x": c["start"][0], "y": c["start"][1],
                      "skill": c["skill"]} for c in sc["couriers"]],
    }
