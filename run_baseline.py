import pandas as pd
from data_gen import make_scenario
from scheduler import round_robin, greedy_edf, naive_eta
from evaluate import evaluate

N_SCENARIOS = 20
rows = {"Round-robin": [], "Greedy EDF (naive ETA)": []}
for seed in range(N_SCENARIOS):
    sc = make_scenario(n_parcels=180, n_couriers=8, seed=seed)
    rows["Round-robin"].append(evaluate(round_robin, sc))
    rows["Greedy EDF (naive ETA)"].append(evaluate(greedy_edf, sc, eta_fn=naive_eta))

table = pd.DataFrame({name: pd.DataFrame(r).mean() for name, r in rows.items()}).T.round(2)
print(f"\nAverage over {N_SCENARIOS} scenarios (180 parcels, 8 couriers):\n")
print(table.to_string())
table.to_csv("baseline_results.csv")
