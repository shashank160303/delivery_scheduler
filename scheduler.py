"""Baseline schedulers. Each takes an eta_fn so the ML model can plug in later.

eta_fn(a_loc, b_loc, depart_time_min, courier, rain) -> estimated minutes
"""
from data_gen import euclid, BASE_SPEED_KMH, service_time, SHIFT_START


def naive_eta(a, b, t, courier, rain):
    """What a first-draft system assumes: straight line at constant speed."""
    return euclid(a, b) / BASE_SPEED_KMH * 60.0


def _init_state(couriers):
    return {c["id"]: {"loc": c["start"], "free_at": c.get("t0", SHIFT_START), "route": []} for c in couriers}


def round_robin(parcels, couriers, eta_fn=None, rain=False):
    """Dumbest baseline: deal parcels out in deadline order, ignoring location."""
    state = _init_state(couriers)
    for i, p in enumerate(sorted(parcels, key=lambda x: x["deadline"])):
        state[couriers[i % len(couriers)]["id"]]["route"].append(p)
    return {cid: s["route"] for cid, s in state.items()}


def greedy_edf(parcels, couriers, eta_fn=naive_eta, rain=False):
    """Earliest-Deadline-First order; each parcel goes to the courier whose
    *estimated* arrival is earliest."""
    state = _init_state(couriers)
    for p in sorted(parcels, key=lambda x: x["deadline"]):
        best, best_arr = None, float("inf")
        for c in couriers:
            s = state[c["id"]]
            arr = s["free_at"] + eta_fn(s["loc"], p["loc"], s["free_at"], c, rain)
            if arr < best_arr:
                best, best_arr = c["id"], arr
        s = state[best]
        s["route"].append(p)
        s["free_at"] = best_arr + service_time(p["weight"])
        s["loc"] = p["loc"]
    return {cid: s["route"] for cid, s in state.items()}
