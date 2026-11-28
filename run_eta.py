import pandas as pd
from data_gen import make_scenario
from scheduler import greedy_edf, naive_eta
from evaluate import evaluate
from eta_model import train, make_ml_eta

model, report, importance = train()
print("\n=== ETA model (held-out test set) ===")
print(f"Naive formula MAE : {report['naive_MAE_min']:.2f} min")
print(f"LightGBM MAE      : {report['lgbm_MAE_min']:.2f} min")
print(f"Improvement       : {100*(1-report['lgbm_MAE_min']/report['naive_MAE_min']):.1f}%")
print("Feature importance:", importance)

ml_eta = make_ml_eta(model)
N = 20
rows = {"Greedy EDF (naive ETA)": [], "Greedy EDF (ML ETA)": []}
for seed in range(N):
    sc = make_scenario(seed=seed)
    rows["Greedy EDF (naive ETA)"].append(evaluate(greedy_edf, sc, eta_fn=naive_eta))
    rows["Greedy EDF (ML ETA)"].append(evaluate(greedy_edf, sc, eta_fn=ml_eta))

table = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in rows.items()}).T.round(2)
print(f"\n=== Scheduling results, avg over {N} scenarios ===\n")
print(table.to_string())
table.to_csv("eta_results.csv")
