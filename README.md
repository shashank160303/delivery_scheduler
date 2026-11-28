# ML-Driven Delivery Scheduler

Assigns parcels to couriers under deadlines using **predict-then-optimize**:
ML predicts travel times, a scheduler uses them to build routes.

## Status
- [x] Step 1: synthetic data generator + hidden "true" traffic model
- [x] Step 2: baseline schedulers + evaluator
- [x] Step 3: LightGBM ETA model plugged into the scheduler (run_eta.py)
- [ ] Step 4: OR-Tools VRP with time windows
- [ ] Step 5: delay-risk classifier / demand forecasting
- [ ] Step 6: FastAPI + Streamlit dashboard + Docker

## Run
    pip install -r requirements.txt
    python run_baseline.py      # benchmark baselines
    python data_gen.py          # writes history.csv for ETA training

## How evaluation works
Schedulers plan using *estimated* travel times. Routes are then executed in a
hidden world with rush hour, rain, courier skill, road detours and noise, and
metrics are averaged over 30 noise draws x 20 scenarios. This is what lets an
ML ETA model show a real, measurable gain.

## Baseline results (180 parcels, 8 couriers)
See baseline_results.csv
