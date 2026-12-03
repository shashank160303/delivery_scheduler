"""Streamlit dashboard.   streamlit run dashboard.py   (API must be running)"""
import os

import folium
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.getenv("API_URL", "http://localhost:8000")
LAT0, LON0 = 20.2961, 85.8245          # map overlay centre (visual only)
HIGH_RISK = 0.2
SHIFT_START = 480
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080",
           "#9a6324", "#800000", "#808000", "#000075", "#f032e6", "#469990"]
LABELS = {"greedy_naive": "Greedy EDF (naive ETA)", "greedy_ml": "Greedy EDF (ML ETA)",
          "vrp": "OR-Tools VRP (ML ETA)"}

st.set_page_config(page_title="ML Delivery Scheduler", layout="wide")


def hhmm(m):
    return f"{int(m // 60):02d}:{int(m % 60):02d}"


def latlon(x, y):
    return LAT0 + (y - 10) / 111.0, LON0 + (x - 10) / (111.0 * 0.938)


def api(path, payload=None):
    try:
        r = (requests.post(f"{API_URL}{path}", json=payload, timeout=300) if payload is not None
             else requests.get(f"{API_URL}{path}", timeout=60))
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API error ({API_URL}{path}): {e}")
        st.stop()


def draw_map(couriers, result):
    by_id = {c["id"]: c for c in couriers}
    m = folium.Map(location=[LAT0, LON0], zoom_start=12, tiles="OpenStreetMap")
    pts_all = []
    for k, rt in enumerate(result["routes"]):
        col, c = PALETTE[k % len(PALETTE)], by_id[rt["courier_id"]]
        pts = [latlon(c["x"], c["y"])] + [latlon(s["x"], s["y"]) for s in rt["stops"]]
        pts_all += pts
        folium.PolyLine(pts, color=col, weight=3, opacity=0.75).add_to(m)
        folium.CircleMarker(pts[0], radius=9, color="black", weight=2, fill=True,
                            fill_color=col, fill_opacity=1,
                            tooltip=f"Courier {rt['courier_id']} - {rt['n_stops']} stops").add_to(m)
        for s, p in zip(rt["stops"], pts[1:]):
            risky = s["risk"] is not None and s["risk"] >= HIGH_RISK
            tip = (f"{s['parcel_id']} (#{s['seq']}, {rt['courier_id']})<br>arrive {hhmm(s['planned_arrival'])}"
                   f" / due {hhmm(s['deadline'])}<br>slack {s['slack']:.0f} min"
                   + (f"<br>late-risk {100 * s['risk']:.0f}%" if s["risk"] is not None else ""))
            folium.CircleMarker(p, radius=6 if risky else 4, color="red" if risky else col,
                                weight=3 if risky else 1, fill=True, fill_color=col,
                                fill_opacity=0.9, tooltip=tip).add_to(m)
    if pts_all:
        m.fit_bounds([[min(p[0] for p in pts_all), min(p[1] for p in pts_all)],
                      [max(p[0] for p in pts_all), max(p[1] for p in pts_all)]])
    html = m._repr_html_()
    if hasattr(st, "iframe"):            # newer Streamlit
        st.iframe(html, height=560)
    else:                                # older Streamlit
        components.html(html, height=560)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:                    # older Streamlit
        st.dataframe(df, use_container_width=True, **kw)


def kpis(res):
    s, tw = res["summary"], res["true_world"] or {}
    c = st.columns(5)
    c[0].metric("On-time (true world)", f"{tw['on_time_pct']:.1f}%" if tw else "n/a")
    c[1].metric("Avg lateness", f"{tw['avg_late_min']:.2f} min" if tw else "n/a")
    c[2].metric("Total distance", f"{tw['total_km']:.0f} km" if tw else f"{s['planned_km']:.0f} km")
    c[3].metric("High-risk stops", s["n_high_risk"] if s["n_high_risk"] is not None else "n/a")
    c[4].metric("Solve time", f"{s['solve_seconds']:.1f} s")


def stops_table(res):
    rows = [{"courier": rt["courier_id"], "seq": s["seq"], "parcel": s["parcel_id"],
             "arrive": hhmm(s["planned_arrival"]), "due": hhmm(s["deadline"]),
             "slack_min": round(s["slack"], 1),
             "late_risk_%": None if s["risk"] is None else round(100 * s["risk"], 1)}
            for rt in res["routes"] for s in rt["stops"]]
    return pd.DataFrame(rows)


# ---------------- sidebar ----------------
health = api("/health")
methods = health["methods"]
st.sidebar.title("Scenario")
seed = st.sidebar.number_input("Random seed", 0, 9999, 0)
n_parcels = st.sidebar.slider("Parcels", 20, 250, 180, 10)
n_couriers = st.sidebar.slider("Couriers", 2, 12, 8)
rain = st.sidebar.checkbox("Rain", value=False)
method = st.sidebar.selectbox("Method", methods, index=methods.index("vrp"), format_func=LABELS.get)
tlim = st.sidebar.slider("Optimizer time (s)", 2, 30, 8)
if not health["risk_model_loaded"]:
    st.sidebar.warning("Risk model not trained (run `python train_models.py`): per-stop risk flags are off.")

st.title("ML-driven delivery scheduling")
st.caption("LightGBM ETA + delay-risk model + OR-Tools VRP with time windows. "
           "Coordinates are synthetic (a 20x20 km grid), drawn over Bhubaneswar for visualization only; "
           "lines are straight connections, not road routes.")

tab1, tab2, tab3 = st.tabs(["Schedule & map", "Compare methods", "Re-scheduling"])

# ---------------- tab 1 ----------------
with tab1:
    if st.button("Generate scenario and run scheduler", type="primary"):
        sc = api(f"/demo-scenario?seed={seed}&n_parcels={n_parcels}&n_couriers={n_couriers}")
        payload = {"parcels": sc["parcels"], "couriers": sc["couriers"], "rain": rain,
                   "method": method, "time_limit": tlim, "simulate": True}
        with st.spinner("Optimizing ..."):
            res = api("/schedule", payload)
        st.session_state["run"] = {"payload": payload, "result": res}
        st.session_state.pop("resched", None)
    run = st.session_state.get("run")
    if run:
        kpis(run["result"])
        draw_map(run["payload"]["couriers"], run["result"])
        st.caption("Red rings = stops the risk model flags as likely late (risk >= 20%).")
        with st.expander("Stop-by-stop plan"):
            show_df(stops_table(run["result"]), hide_index=True)
    else:
        st.info("Pick settings in the sidebar and click the button.")

# ---------------- tab 2 ----------------
with tab2:
    run = st.session_state.get("run")
    if not run:
        st.info("Run a scenario in the first tab, then compare methods on the same data.")
    elif st.button("Run all methods on this scenario"):
        rows = {}
        for mth in methods:
            with st.spinner(f"{LABELS[mth]} ..."):
                r = api("/schedule", {**run["payload"], "method": mth})
            rows[LABELS[mth]] = {**r["true_world"], "solve_s": r["summary"]["solve_seconds"]}
        df = pd.DataFrame(rows).T.rename(columns={"on_time_pct": "On-time %", "avg_late_min": "Avg late (min)",
                                                  "total_km": "Total km", "load_std_min": "Load std (min)"})
        show_df(df.round(2))
        st.bar_chart(df["On-time %"])
        st.caption("One scenario only: see the README for the 20-scenario benchmark.")

# ---------------- tab 3 ----------------
with tab3:
    run = st.session_state.get("run")
    if not run:
        st.info("Run a scenario first.")
    else:
        res, payload = run["result"], run["payload"]
        c1, c2, c3 = st.columns(3)
        now = c1.slider("Current time", 8 * 60, 19 * 60, 12 * 60, 15, format="%d min")
        c1.caption(f"= {hhmm(now)}")
        offline = c2.selectbox("Courier goes offline", ["(none)"] + [c["id"] for c in payload["couriers"]])
        urgent = c3.checkbox("Add an urgent parcel", value=True)
        urgent_due = c3.number_input("Urgent parcel due in (min)", 20, 240, 60)
        if st.button("Re-plan from now"):
            by_c = {c["id"]: c for c in payload["couriers"]}
            done, new_couriers = set(), []
            for rt in res["routes"]:
                c = by_c[rt["courier_id"]]
                pos, avail = (c["x"], c["y"]), max(now, c.get("available_from") or SHIFT_START)
                for s in rt["stops"]:
                    if s["planned_arrival"] <= now:
                        done.add(s["parcel_id"])
                        pos = (s["x"], s["y"])
                        avail = max(now, s["planned_arrival"] + s["service_min"])
                if rt["courier_id"] != offline:
                    new_couriers.append({"id": c["id"], "x": pos[0], "y": pos[1],
                                         "skill": c["skill"], "available_from": avail})
            remaining = [p for p in payload["parcels"] if p["id"] not in done]
            if urgent:
                remaining.append({"id": "URGENT", "x": 10.0, "y": 10.0, "weight": 1.0,
                                  "deadline": now + urgent_due})
            if not new_couriers or not remaining:
                st.warning("Nothing to re-plan (no couriers left or no parcels remaining).")
            else:
                new_payload = {**payload, "parcels": remaining, "couriers": new_couriers}
                with st.spinner("Re-optimizing ..."):
                    st.session_state["resched"] = {"payload": new_payload,
                                                   "result": api("/schedule", new_payload),
                                                   "done": len(done)}
        rs = st.session_state.get("resched")
        if rs:
            st.success(f"{rs['done']} parcels already delivered; re-planned {len(rs['payload']['parcels'])} "
                       f"remaining parcels across {len(rs['payload']['couriers'])} couriers.")
            kpis(rs["result"])
            draw_map(rs["payload"]["couriers"], rs["result"])
