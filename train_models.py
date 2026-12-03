"""Train the ETA model and the delay-risk model.   python train_models.py [--quick]"""
import argparse
from eta_model import train
from risk_model import generate_risk_data, train_risk

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="fewer risk scenarios (~3x faster)")
ap.add_argument("--risk-scenarios", type=int, default=50)
args = ap.parse_args()

model, rep, _ = train()
print(f"ETA model  MAE naive {rep['naive_MAE_min']:.2f} -> LightGBM {rep['lgbm_MAE_min']:.2f} min")

n = 15 if args.quick else args.risk_scenarios
print(f"Generating risk training data from {n} planned scenarios ...")
df = generate_risk_data(model, n_scenarios=n)
df.to_csv("risk_data.csv", index=False)
_, r = train_risk(df)
print(f"\nDelay-risk model (held-out scenarios, {len(df):,} rows total)")
print(f"  late rate           : {100*r['late_rate']:.1f}%")
print(f"  AUC LightGBM        : {r['AUC_lgbm']:.3f}")
print(f"  AUC slack-only rule : {r['AUC_slack_only']:.3f}")
print(f"  Brier  model / const: {r['brier']:.4f} / {r['brier_constant']:.4f}")
print("  Calibration (predicted vs actual late rate):")
print(r["calibration"].to_string())
