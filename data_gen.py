"""Synthetic data generator + the hidden 'true' world model.

The scheduler never sees true_travel_time directly. Baselines guess with
distance/speed; the ML model (Step 3) will learn it from history logs.
Time unit: minutes since midnight. Distance unit: km.
"""
import numpy as np
import pandas as pd

SHIFT_START = 8 * 60      # 08:00
SHIFT_END = 20 * 60       # 20:00
DETOUR = 1.3              # roads are longer than straight lines
BASE_SPEED_KMH = 30.0
GRID_KM = 20.0


def euclid(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def traffic_factor(t_min):
    """Rush hours (08-10, 17-20) slow everything down."""
    h = (t_min / 60.0) % 24
    return 1.5 if (8 <= h < 10 or 17 <= h < 20) else 1.0


def true_travel_time(a, b, t_min, skill, rain, rng):
    """Actual minutes to travel a->b departing at t_min (hidden ground truth)."""
    road_km = euclid(a, b) * DETOUR
    speed = BASE_SPEED_KMH * skill / (traffic_factor(t_min) * (1.25 if rain else 1.0))
    return road_km / speed * 60.0 * rng.lognormal(0, 0.15)


def service_time(weight):
    return 3.0 + 0.5 * weight   # minutes spent handing over the parcel


def make_couriers(n, rng):
    return [
        {
            "id": f"C{i+1}",
            "start": tuple(rng.uniform(0, GRID_KM, 2)),   # depot / start position
            "skill": float(rng.uniform(0.9, 1.1)),          # experience -> speed
        }
        for i in range(n)
    ]


def make_parcels(n, rng, shift_start=SHIFT_START):
    return [
        {
            "id": f"P{i+1}",
            "loc": tuple(rng.uniform(0, GRID_KM, 2)),
            "weight": float(rng.uniform(0.5, 10)),
            "deadline": float(shift_start + rng.uniform(90, 600)),
        }
        for i in range(n)
    ]


def make_scenario(n_parcels=180, n_couriers=8, seed=0, rain_prob=0.3):
    rng = np.random.default_rng(seed)
    return {
        "parcels": make_parcels(n_parcels, rng),
        "couriers": make_couriers(n_couriers, rng),
        "rain": bool(rng.random() < rain_prob),
    }


def make_history(n=20000, seed=123):
    """Past delivery logs: the training set for the ETA model (Step 3)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        a, b = rng.uniform(0, GRID_KM, 2), rng.uniform(0, GRID_KM, 2)
        t = rng.uniform(SHIFT_START, SHIFT_END)
        skill = rng.uniform(0.9, 1.1)
        rain = bool(rng.random() < 0.3)
        w = rng.uniform(0.5, 10)
        travel = true_travel_time(a, b, t, skill, rain, rng)
        rows.append({
            "dist_km": euclid(a, b), "hour": t / 60.0, "rain": int(rain),
            "weight": w, "skill": skill,
            "dx": abs(a[0]-b[0]), "dy": abs(a[1]-b[1]),
            "travel_min": travel,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    make_history().to_csv("history.csv", index=False)
    print("Saved history.csv")
