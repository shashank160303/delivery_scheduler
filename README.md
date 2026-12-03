# ML-Driven Delivery Scheduler

Assigns parcels to couriers under deadlines with **predict-then-optimize**:
a LightGBM model predicts travel times, an OR-Tools VRP (hard deadline windows)
builds the routes, a FastAPI service exposes it, and a Streamlit dashboard
shows routes on a map, compares methods and re-plans mid-day.

```
history logs -> LightGBM ETA model -> per-courier travel-time matrices --+
parcels, couriers, weather ----------------------------------------------+
                                  OR-Tools VRP-TW (warm-started) <-------+
                                           |  best plan chosen by an honest sequential timeline
                                           v
                    FastAPI /schedule  ->  Streamlit dashboard (map, compare, re-plan)
```

## Results: 20 random scenarios, 180 parcels, 8 couriers (all data synthetic)

Plans are built from *estimated* travel times, then executed in a hidden "true world"
(rush hour, rain, courier skill, road detours, noise), 30 noise draws per plan.

| Method | On-time % | Avg late (min) | Total km | Load std (min) |
|---|---|---|---|---|
| Greedy EDF, naive ETA (distance / 30 km/h) | 87.1 | 4.00 | 1303 | 31.6 |
| Greedy EDF, ML ETA | 93.4 | 1.32 | 1259 | 18.6 |
| OR-Tools VRP, ML ETA | **99.2** | **0.08** | **958** | 32.6 |

* VRP vs naive greedy: on-time +12 points, distance -26%. VRP vs ML greedy: distance -24%.
* Load balance is *worse* than ML greedy (32.6 vs 18.6 min std): the optimizer packs routes without balancing them.
* ETA model MAE on held-out data: **14.58 min (naive) -> 4.30 min (LightGBM)**, -70%.
* Reproduce: `python run_vrp.py 20` (about 8 minutes on one core).

## Known limitations (read before quoting numbers)

* **Synthetic data.** The "true world" is a simulator I wrote, so absolute numbers show how
  well the pipeline learns *that* simulator, not how it would do on real roads.
* **Light-load scenarios were only spot-checked.** The benchmark above is the heavy case
  (180 parcels / 8 couriers). In the few light cases I tried (e.g. 60 parcels / 4 couriers) the
  optimizer cut distance by about 75% but gave up roughly one point of on-time versus greedy
  (98.8% vs 100%), because it plans closer to the deadlines. I did not benchmark that regime.
* **The delay-risk model adds little.** Stop-level late-risk classifier: AUC 0.995, no better than
  the one-line rule "negative planned slack = late" (0.997). Only ~0.3% of stops end up late,
  so there is little left to predict. It is kept for per-stop risk flags in the dashboard,
  not as a source of accuracy.
* Load balance (std of courier finish times) is not optimised directly.
* Docker files are provided but could not be built in my environment: untested.

## What went wrong along the way (worth knowing for interviews)

My first optimizer used *soft* deadline bounds plus a global span cost. Computing its objective
by hand showed OR-Tools returned plans **far worse than the greedy plan it started from**
(objective 41,788 vs 4,005): the search handled that cost combination unreliably. My earlier
headline numbers (including a "-67% distance" claim) were an artifact: the optimizer was
effectively shortening routes and ignoring deadlines. Fixes:

1. Hard deadline windows + a large per-parcel drop penalty (maximises the *count* of on-time
   parcels); dropped parcels are re-inserted where they add the least lateness.
2. A second bug: the travel-time matrix priced each leg at the time the *greedy* plan visited
   the parcel. All routes start at 08:00 (rush hour, 1.5x slower), so the optimizer shuffled
   rush-hour legs onto parcels priced as off-peak. Parcels are now re-priced at the earliest
   time they have been visited, over 3 iterations.
3. The final plan is the best candidate under a sequential ML timeline, so it is never worse
   than greedy under that timeline. A risk-aware re-optimization built on the faulty version
   was removed.
4. A third bug: the solver also asks the transit callback about arcs leaving a route's dummy
   end node, and my matrix lookup raised `IndexError` there. On Linux these errors were
   silently swallowed (and quietly degraded the solves); on Windows the same call crashed with an
   `OverflowError`. The callback now returns 0 for those arcs, and the code counts and warns about
   any callback error during a solve. Fixing it improved the benchmark (98.5% -> 99.2% on-time,
   1069 -> 958 km), so earlier published numbers in this project's history were understated.

## Run it

```bash
pip install -r requirements.txt
python train_models.py --quick        # ETA model + risk model (a few minutes)
uvicorn api:app --port 8000           # API docs: http://localhost:8000/docs
streamlit run dashboard.py            # second terminal; http://localhost:8501
pytest -q                             # API tests
```
Docker: `docker compose up --build` (API :8000, dashboard :8501).

Example: `GET /demo-scenario?seed=2&n_parcels=120` returns a scenario; `POST /schedule` with it plus
`{"method": "vrp", "time_limit": 8}` returns routes, per-stop planned arrival / slack / late-risk,
planned KPIs and (with `simulate: true`) true-world KPIs. Methods: `greedy_naive`, `greedy_ml`, `vrp`.
Couriers accept `available_from` (minutes since midnight) so the dashboard can re-plan from "now"
after a courier goes offline or an urgent parcel arrives.

## Files

| File | Purpose |
|---|---|
| `data_gen.py` | scenario generator + hidden true-world travel model |
| `scheduler.py` | round-robin and greedy EDF baselines |
| `eta_model.py` | LightGBM ETA model, batch travel-time matrices |
| `vrp_scheduler.py` | OR-Tools VRP: hard windows, iterative re-pricing, best-candidate guard |
| `risk_model.py`, `train_models.py` | per-stop delay-risk classifier and training CLI |
| `evaluate.py` | executes plans in the true world, computes metrics |
| `service.py`, `api.py`, `test_api.py` | scheduling engine, FastAPI app, tests |
| `dashboard.py` | Streamlit UI (map coordinates are synthetic, drawn over Bhubaneswar for visuals only) |
| `run_baseline.py`, `run_eta.py`, `run_vrp.py` | benchmarks per step |
