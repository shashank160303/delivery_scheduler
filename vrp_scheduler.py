"""OR-Tools VRP with (soft) time windows, driven by ML-predicted travel times.

Pipeline: greedy ML plan -> estimate when each parcel will be visited ->
build per-courier ML travel-time matrices at those times -> optimize all
routes jointly, warm-started from the greedy plan.
"""
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from data_gen import SHIFT_START, service_time
from eta_model import make_ml_eta, eta_matrix
from scheduler import greedy_edf

LATE_PENALTY = 60     # cost per minute late (travel cost is ~1 per minute)
SPAN_COEF = 5         # pushes towards balanced finish times


def _visit_times(routes, couriers, eta_fn, rain):
    """Estimated departure time (after service) from each parcel in a plan."""
    times = {}
    for c in couriers:
        loc, t = c["start"], SHIFT_START
        for p in routes[c["id"]]:
            t += eta_fn(loc, p["loc"], t, c, rain) + service_time(p["weight"])
            times[p["id"]] = t
            loc = p["loc"]
    return times


def make_vrp_scheduler(model, time_limit=10, buffer=0.0):
    ml_eta = make_ml_eta(model)

    def schedule(parcels, couriers, rain=False, **_ignored):
        V, P = len(couriers), len(parcels)
        end_node = V + P
        # 1) warm start + rough time-of-day for every node
        warm = greedy_edf(parcels, couriers, eta_fn=ml_eta, rain=rain)
        vt = _visit_times(warm, couriers, ml_eta, rain)
        dep = [SHIFT_START] * V + [vt[p["id"]] for p in parcels]
        locs = [c["start"] for c in couriers] + [p["loc"] for p in parcels]
        svc = [0] * V + [int(round(service_time(p["weight"]))) for p in parcels]

        # 2) one ML travel-time matrix per courier (skill differs)
        mats = [np.rint(eta_matrix(model, locs, dep, c["skill"], rain)).astype(int)
                for c in couriers]

        # 3) routing model
        manager = pywrapcp.RoutingIndexManager(P + V + 1, V, list(range(V)), [end_node] * V)
        routing = pywrapcp.RoutingModel(manager)

        def cb_for(v):
            M = mats[v]
            def cb(i, j):
                a, b = manager.IndexToNode(i), manager.IndexToNode(j)
                return 0 if b == end_node else int(M[a][b] + svc[a])
            return routing.RegisterTransitCallback(cb)

        cbs = [cb_for(v) for v in range(V)]
        for v, cb in enumerate(cbs):
            routing.SetArcCostEvaluatorOfVehicle(cb, v)
        routing.AddDimensionWithVehicleTransits(cbs, 0, 3000, False, "Time")
        time_dim = routing.GetDimensionOrDie("Time")
        for v in range(V):
            time_dim.CumulVar(routing.Start(v)).SetRange(SHIFT_START, SHIFT_START)
        for k, p in enumerate(parcels):
            idx = manager.NodeToIndex(V + k)
            time_dim.SetCumulVarSoftUpperBound(idx, int(p["deadline"] - buffer), LATE_PENALTY)
        time_dim.SetGlobalSpanCostCoefficient(SPAN_COEF)

        # 4) solve, starting from the greedy plan
        params = pywrapcp.DefaultRoutingSearchParameters()
        params.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
        params.time_limit.FromSeconds(time_limit)
        idx_of = {p["id"]: V + k for k, p in enumerate(parcels)}
        init = routing.ReadAssignmentFromRoutes(
            [[idx_of[p["id"]] for p in warm[c["id"]]] for c in couriers], True)
        sol = routing.SolveFromAssignmentWithParameters(init, params) if init \
            else routing.SolveWithParameters(params)
        if sol is None:          # safety net: fall back to the greedy plan
            return warm

        routes = {}
        for v, c in enumerate(couriers):
            i, r = routing.Start(v), []
            while not routing.IsEnd(i):
                n = manager.IndexToNode(i)
                if V <= n < end_node:
                    r.append(parcels[n - V])
                i = sol.Value(routing.NextVar(i))
            routes[c["id"]] = r
        return routes

    return schedule
