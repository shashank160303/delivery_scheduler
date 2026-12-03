"""Execute planned routes in the TRUE world and compute metrics."""
import numpy as np
from data_gen import true_travel_time, service_time, euclid, DETOUR, SHIFT_START


def simulate(routes, couriers, rain, seed):
    rng = np.random.default_rng(seed)
    by_id = {c["id"]: c for c in couriers}
    late_min, on_time, total, dist, finish, counts = [], 0, 0, 0.0, [], []
    for cid, route in routes.items():
        c = by_id[cid]
        loc, t = c["start"], c.get("t0", SHIFT_START)
        for p in route:
            t += true_travel_time(loc, p["loc"], t, c["skill"], rain, rng)
            dist += euclid(loc, p["loc"]) * DETOUR
            late = max(0.0, t - p["deadline"])
            late_min.append(late)
            on_time += late == 0
            total += 1
            t += service_time(p["weight"])
            loc = p["loc"]
        finish.append(t)
        counts.append(len(route))
    return {
        "on_time_pct": 100 * on_time / total,
        "avg_late_min": float(np.mean(late_min)),
        "total_km": dist,
        "load_std_min": float(np.std(finish)),   # lower = better balanced
    }


def evaluate(scheduler, scenario, eta_fn=None, n_runs=30):
    """Plan once, then execute under n_runs random traffic noise draws."""
    kwargs = {"eta_fn": eta_fn} if eta_fn else {}
    routes = scheduler(scenario["parcels"], scenario["couriers"],
                       rain=scenario["rain"], **kwargs)
    runs = [simulate(routes, scenario["couriers"], scenario["rain"], seed=s)
            for s in range(n_runs)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def execute_arrivals(routes, couriers, rain, seed):
    """Run routes in the true world; return {parcel_id: arrival_time_min}."""
    rng = np.random.default_rng(seed)
    by_id = {c["id"]: c for c in couriers}
    out = {}
    for cid, route in routes.items():
        c = by_id[cid]
        loc, t = c["start"], c.get("t0", SHIFT_START)
        for p in route:
            t += true_travel_time(loc, p["loc"], t, c["skill"], rain, rng)
            out[p["id"]] = t
            t += service_time(p["weight"])
            loc = p["loc"]
    return out
