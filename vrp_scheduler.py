"""OR-Tools VRP with HARD deadline windows, driven by ML-predicted travel times.

Pipeline: greedy ML plan -> estimate when each parcel will be visited ->
build per-courier ML travel-time matrices at those times -> optimize all
routes jointly, warm-started from the greedy plan.

Parcels that cannot meet their deadline are *dropped* by the solver (large
drop penalty, so the number of on-time parcels is maximised) and then
re-inserted where they add the least lateness.

NOTE: an earlier version used soft deadline bounds + a global span cost. The
solver's local search handled that combination unreliably (it returned plans
far worse than its own warm start), so it was replaced by this formulation.
"""
import gc
import warnings

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from data_gen import SHIFT_START, service_time
from eta_model import make_ml_eta, eta_matrix
from scheduler import greedy_edf

DROP_PENALTY = 10_000   # >> any travel-time saving, so on-time count dominates


def _visit_times(routes, couriers, eta_fn, rain):
    """Estimated departure time (after service) from each parcel in a plan."""
    times = {}
    for c in couriers:
        loc, t = c["start"], c.get("t0", SHIFT_START)
        for p in routes[c["id"]]:
            t += eta_fn(loc, p["loc"], t, c, rain) + service_time(p["weight"])
            times[p["id"]] = t
            loc = p["loc"]
    return times


def _timeline(route_nodes, v, t0, M, svc):
    """Arrival time at each node of a route (same arithmetic as the solver)."""
    prev, t, out = v, t0, []
    for n in route_nodes:
        t += M[prev][n] + svc[prev]
        out.append(t)
        prev = n
    return out


def make_vrp_scheduler(model, time_limit=10, buffer=0.0, iterations=3, buffer_k=0.0):
    """buffer: constant safety margin (min). buffer_k: extra margin that grows with
    sqrt(time until the deadline), mimicking accumulated travel-time noise."""
    ml_eta = make_ml_eta(model)

    def solve_once(parcels, couriers, rain, buffers, init_routes, tl, dep_state):
        V, P = len(couriers), len(parcels)
        end_node = V + P
        t0s = [int(round(c.get("t0", SHIFT_START))) for c in couriers]
        warm = init_routes or greedy_edf(parcels, couriers, eta_fn=ml_eta, rain=rain)
        dep = t0s + [dep_state[p["id"]] for p in parcels]
        locs = [c["start"] for c in couriers] + [p["loc"] for p in parcels]
        svc = [0] * V + [int(round(service_time(p["weight"]))) for p in parcels]
        mats = [np.rint(eta_matrix(model, locs, dep, c["skill"], rain)).astype(int)
                for c in couriers]
        deadline = [int(p["deadline"]) for p in parcels]
        tmin = min(t0s)
        ub = [int(p["deadline"] - buffers.get(
                  p["id"], buffer + buffer_k * np.sqrt(max(0.0, p["deadline"] - tmin))))
              for p in parcels]

        manager = pywrapcp.RoutingIndexManager(P + V + 1, V, list(range(V)), [end_node] * V)
        routing = pywrapcp.RoutingModel(manager)

        # index -> node table, built once (faster than calling into OR-Tools per lookup,
        # and avoids an OverflowError seen with some Windows builds of OR-Tools)
        n_idx = routing.Size() + V
        idx2node = [manager.IndexToNode(k) for k in range(n_idx)]

        state = {"in_solve": False, "errors": 0}

        def cb_for(v):
            M = mats[v].tolist()
            def cb(i, j):
                try:
                    if not (0 <= i < n_idx and 0 <= j < n_idx):
                        return 0                  # defensive: ignore out-of-range indices
                    a, b = idx2node[i], idx2node[j]
                    if a >= end_node or b >= end_node:
                        return 0                  # arcs touching the dummy end node cost nothing
                    return int(M[a][b] + svc[a])
                except Exception:                 # OR-Tools may call back during GC/teardown
                    if state["in_solve"]:
                        state["errors"] += 1
                    return 0
            return routing.RegisterTransitCallback(cb)

        cbs = [cb_for(v) for v in range(V)]
        for v, cb in enumerate(cbs):
            routing.SetArcCostEvaluatorOfVehicle(cb, v)
        routing.AddDimensionWithVehicleTransits(cbs, 0, 3000, False, "Time")
        time_dim = routing.GetDimensionOrDie("Time")
        for v in range(V):
            time_dim.CumulVar(routing.Start(v)).SetRange(t0s[v], t0s[v])
        for k in range(P):
            idx = manager.NodeToIndex(V + k)
            time_dim.CumulVar(idx).SetRange(0, ub[k])          # hard deadline
            routing.AddDisjunction([idx], DROP_PENALTY)        # may be dropped

        params = pywrapcp.DefaultRoutingSearchParameters()
        params.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
        params.time_limit.FromSeconds(tl)

        # warm start: keep only the stops that are feasible under the hard windows
        node_of = {p["id"]: V + k for k, p in enumerate(parcels)}
        init_nodes = []
        for v, c in enumerate(couriers):
            prev, t, keep = v, t0s[v], []
            for p in warm[c["id"]]:
                n = node_of[p["id"]]
                arr = t + mats[v][prev][n] + svc[prev]
                if arr <= ub[n - V]:
                    keep.append(n)
                    prev, t = n, arr
            init_nodes.append(keep)
        # Garbage collection must not run while the solver calls back into Python: it can
        # destroy old OR-Tools objects re-entrantly (this crashed some Windows installs).
        gc.disable()
        state["in_solve"] = True
        try:
            init = routing.ReadAssignmentFromRoutes(init_nodes, True)
            sol = (routing.SolveFromAssignmentWithParameters(init, params) if init
                   else routing.SolveWithParameters(params))
        finally:
            state["in_solve"] = False
            gc.enable()
        if state["errors"]:
            warnings.warn(f"OR-Tools callback raised {state['errors']} errors during the solve; "
                          "plan quality may be reduced")
        if sol is None:
            return warm

        routes_nodes = []
        for v in range(V):
            i, r = routing.Start(v), []
            while not routing.IsEnd(i):
                n = manager.IndexToNode(i)
                if V <= n < end_node:
                    r.append(n)
                i = sol.Value(routing.NextVar(i))
            routes_nodes.append(r)

        # re-insert dropped parcels where they add the least lateness (then least time)
        placed = {n for r in routes_nodes for n in r}
        for n in sorted((V + k for k in range(P) if V + k not in placed),
                        key=lambda n: deadline[n - V]):
            best, best_key = None, None
            for v in range(V):
                base = _timeline(routes_nodes[v], v, t0s[v], mats[v], svc)
                base_late = sum(max(0, a - deadline[m - V]) for a, m in zip(base, routes_nodes[v]))
                base_end = base[-1] if base else t0s[v]
                for pos in range(len(routes_nodes[v]) + 1):
                    cand = routes_nodes[v][:pos] + [n] + routes_nodes[v][pos:]
                    arr = _timeline(cand, v, t0s[v], mats[v], svc)
                    late = sum(max(0, a - deadline[m - V]) for a, m in zip(arr, cand))
                    key = (late - base_late, arr[-1] - base_end)
                    if best_key is None or key < best_key:
                        best, best_key = (v, pos), key
            v, pos = best
            routes_nodes[v].insert(pos, n)

        return {c["id"]: [parcels[n - V] for n in routes_nodes[v]]
                for v, c in enumerate(couriers)}

    def quality(routes, couriers, rain, ub_by_id, dl_by_id):
        """Honest sequential-timeline score: (#stops past buffered deadline,
        total minutes past real deadline, km). Lower is better."""
        from data_gen import euclid
        n_late = late_min = km = 0.0
        for c in couriers:
            loc, t = c["start"], c.get("t0", SHIFT_START)
            for p in routes[c["id"]]:
                t += ml_eta(loc, p["loc"], t, c, rain)
                n_late += t > ub_by_id[p["id"]]
                late_min += max(0.0, t - dl_by_id[p["id"]])
                km += euclid(loc, p["loc"])
                t += service_time(p["weight"])
                loc = p["loc"]
        return (n_late, round(late_min, 1), km)

    def schedule(parcels, couriers, rain=False, buffers=None, init_routes=None, **_ignored):
        """Iterate: each solve re-prices parcels at the EARLIEST time they have been
        visited so far (rush hour is slower, so this is conservative and converges).
        The returned plan is the best candidate under an honest sequential timeline,
        so it is never worse than the greedy plan it started from."""
        buffers = buffers or {}
        tl = max(1, int(time_limit // iterations))
        tmin = min(c.get("t0", SHIFT_START) for c in couriers)
        dl = {p["id"]: p["deadline"] for p in parcels}
        ub = {p["id"]: p["deadline"] - buffers.get(
                  p["id"], buffer + buffer_k * np.sqrt(max(0.0, p["deadline"] - tmin)))
              for p in parcels}
        warm = init_routes or greedy_edf(parcels, couriers, eta_fn=ml_eta, rain=rain)
        dep_state = dict(_visit_times(warm, couriers, ml_eta, rain))
        cands, cur = [warm], warm
        for _ in range(iterations):
            cur = solve_once(parcels, couriers, rain, buffers, cur, tl, dep_state)
            for pid, t in _visit_times(cur, couriers, ml_eta, rain).items():
                dep_state[pid] = min(dep_state[pid], t)
            cands.append(cur)
        return min(cands, key=lambda r: quality(r, couriers, rain, ub, dl))

    return schedule
