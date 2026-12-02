"""Full comparison: naive greedy vs ML greedy vs OR-Tools VRP (+ML)."""
import os
import sys
from multiprocessing import Pool

import joblib
import pandas as pd

from data_gen import make_scenario
from eta_model import MODEL_PATH, make_ml_eta, train
from evaluate import evaluate
from scheduler import greedy_edf, naive_eta
from vrp_scheduler import make_vrp_scheduler

N_SCENARIOS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
TIME_LIMIT = 8   # seconds of optimization per scenario


def run_one(seed):
    model = joblib.load(MODEL_PATH)
    ml = make_ml_eta(model)
    sc = make_scenario(seed=seed)
    return {
        "1. Greedy EDF (naive ETA)": evaluate(greedy_edf, sc, eta_fn=naive_eta),
        "2. Greedy EDF (ML ETA)": evaluate(greedy_edf, sc, eta_fn=ml),
        "3. OR-Tools VRP (ML ETA)": evaluate(make_vrp_scheduler(model, TIME_LIMIT), sc),
        "4. OR-Tools VRP (ML ETA + 5 min buffer)":
            evaluate(make_vrp_scheduler(model, TIME_LIMIT, buffer=5), sc),
    }


if __name__ == "__main__":
    train()   # saves eta_model.joblib
    workers = max(1, min(4, os.cpu_count() or 1))
    with Pool(workers) as pool:
        results = pool.map(run_one, range(N_SCENARIOS))
    methods = results[0].keys()
    table = pd.DataFrame(
        {m: pd.DataFrame([r[m] for r in results]).mean() for m in methods}).T.round(2)
    print(f"\n=== Results, avg over {N_SCENARIOS} scenarios (180 parcels, 8 couriers) ===\n")
    print(table.to_string())
    table.to_csv("vrp_results.csv")
