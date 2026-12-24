"""Simulated hospital layer on top of the baseline Random Forest."""
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from alert_engine import load_model_and_features
from simulate_traffic import TEST_PATH

# name, zone, clinical criticality
ASSETS = [
    ("Patient Monitor 1", "ICU", "Critical"), ("Patient Monitor 2", "ICU", "Critical"),
    ("Ventilator", "ICU", "Critical"), ("Nurse Workstation", "ICU", "Medium"),
    ("MRI Scanner", "Radiology", "High"), ("CT Scanner", "Radiology", "High"),
    ("Imaging Workstation", "Radiology", "Medium"),
    ("Lab Analyser", "Laboratory", "High"), ("Lab Workstation", "Laboratory", "Medium"),
    ("Medication Server", "Pharmacy", "High"), ("Pharmacy Workstation", "Pharmacy", "Medium"),
    ("HMS Server", "Hospital IT", "Critical"), ("Database Server", "Hospital IT", "Critical"),
    ("Auth Server", "Hospital IT", "Critical"), ("Admin Workstation", "Hospital IT", "Low"),
]
NAMES = [a[0] for a in ASSETS]

@st.cache_resource
def load():
    model, cols = load_model_and_features()
    return model, cols, pd.read_csv(TEST_PATH)

@st.cache_data
def run_detection(attacked, n=50):
    """Attacked devices replay 70% attack records; the others replay benign ones."""
    model, cols, df = load()
    benign = df[df.label.str.lower() == "benign"]
    attack = df[df.label.str.lower() != "benign"]
    parts = []
    for i, name in enumerate(NAMES):
        k = int(n * 0.7) if name in attacked else 0
        rows = pd.concat([attack.sample(k, random_state=i),
                          benign.sample(n - k, random_state=i)])
        parts.append(rows.assign(device=name))
    ev = pd.concat(parts, ignore_index=True)
    ev["flag"] = model.predict(ev[cols]) == "attack"
    ev["confidence"] = model.predict_proba(ev[cols]).max(axis=1).round(3)
    return ev

def scenario_picker():
    saved = st.session_state.get("saved_attacked", ["CT Scanner", "Lab Workstation"])
    st.session_state.saved_attacked = st.sidebar.multiselect(
        "Scenario: devices under attack", NAMES, default=saved)

def state():
    ev = run_detection(tuple(sorted(st.session_state.saved_attacked)))
    q = st.session_state.setdefault("quarantined", {})
    share = ev.groupby("device").flag.mean()
    t = pd.DataFrame(ASSETS, columns=["Device", "Zone", "Criticality"])
    t["Threat activity %"] = (t.Device.map(share) * 100).round()
    t["Status"] = ["Quarantined" if d in q else "Suspicious" if s >= 20 else "No anomaly observed"
                   for d, s in zip(t.Device, t["Threat activity %"])]
    return ev, t

def overview():
    st.title("Hospital Security Overview")
    ev, t = state()
    for col, (label, value) in zip(st.columns(4), [
            ("Assets", len(t)), ("Zones", t.Zone.nunique()),
            ("Suspicious assets", int((t.Status == "Suspicious").sum())),
            ("Flagged events", int(ev.flag.sum()))]):
        col.metric(label, value)
    st.subheader("Highest threat activity")
    st.dataframe(t.sort_values("Threat activity %", ascending=False).head(6), hide_index=True)
    st.subheader("Flagged events by zone")
    st.bar_chart(ev[ev.flag].device.map(dict(zip(t.Device, t.Zone))).value_counts())
    st.caption("Threat activity is only one risk factor. Vulnerability, exploit, exposure "
               "and control data are not connected yet, so overall cyber risk is unknown.")

def devices():
    st.title("Asset Inventory")
    ev, t = state()
    zones = st.multiselect("Zone", sorted(t.Zone.unique()))
    st.dataframe(t[t.Zone.isin(zones)] if zones else t, hide_index=True)
    name = st.selectbox("Device profile", NAMES)
    mine = ev[ev.device == name]
    st.write(f"**{name}**: {int(mine.flag.sum())} of {len(mine)} events flagged")
    st.dataframe(mine[mine.flag][["label", "confidence", "Rate"]].head(20), hide_index=True)

def network():
    st.title("Network Map")
    _, t = state()
    colors = {"Suspicious": "red", "Quarantined": "gray", "No anomaly observed": "green"}
    centres = {"ICU": (0, 4), "Radiology": (4, 4), "Laboratory": (8, 4),
               "Pharmacy": (1.5, 0), "Hospital IT": (6, 0)}
    fig = go.Figure()
    for zone, (x, y) in centres.items():
        group = t[t.Zone == zone].reset_index(drop=True)
        fig.add_shape(type="circle", x0=x-1.7, x1=x+1.7, y0=y-1.7, y1=y+1.7, line_color="gray")
        fig.add_annotation(x=x, y=y+1.95, text=zone, showarrow=False)
        angles = [2 * math.pi * i / len(group) for i in range(len(group))]
        fig.add_scatter(
            x=[x + math.cos(a) for a in angles], y=[y + math.sin(a) for a in angles],
            mode="markers+text", text=group.Device, textposition="bottom center",
            marker=dict(size=20, color=[colors[s] for s in group.Status]),
            hovertext=group.Status)
    fig.update_layout(showlegend=False, height=620, margin=dict(l=0, r=0, t=20, b=0))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    st.plotly_chart(fig)
    st.caption("Red: suspicious. Gray: quarantined (simulated). Green: no anomaly observed. "
               "Connection lines need source and destination data, which this dataset lacks.")

def nodes():
    st.title("Zone IDS Nodes")
    ev, t = state()
    down = st.toggle("Simulate central controller outage")
    ev = ev.assign(zone=ev.device.map(dict(zip(t.Device, t.Zone))))
    summary = ev.groupby("zone").agg(events=("flag", "size"), alerts=("flag", "sum"))
    summary["sync"] = "Buffered locally" if down else "Synced"
    st.dataframe(summary)
    if down:
        st.warning("Simulated outage: nodes keep detecting and hold alerts until restored.")
    st.subheader("Alert workflow")
    alerts = ev[ev.flag].groupby(["zone", "device"]).size().reset_index(name="events")
    alerts["status"] = "New"
    st.data_editor(alerts, hide_index=True, disabled=["zone", "device", "events"],
                   column_config={"status": st.column_config.SelectboxColumn(
                       options=["New", "Investigating", "Confirmed", "False positive", "Resolved"])})

def response():
    st.title("Response Center (simulation only)")
    _, t = state()
    q = st.session_state.quarantined
    targets = t[t.Status == "Suspicious"].Device.tolist()
    if targets:
        name = st.selectbox("Target", targets)
        row = t[t.Device == name].iloc[0]
        st.write(f"Zone: {row.Zone}. Clinical criticality: {row.Criticality}. "
                 f"Flagged activity: {row['Threat activity %']:.0f}%.")
        ok = st.checkbox("Security review approved", key=f"sec_{name}")
        if row.Criticality in ("Critical", "High"):
            clinical = st.checkbox("Clinical/biomedical approval", key=f"clin_{name}")
            ok = ok and clinical
        if st.button("Simulate quarantine", disabled=not ok):
            q[name] = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%H:%M:%S")
            st.rerun()
    else:
        st.info("No suspicious devices waiting for action.")
    for name, when in list(q.items()):
        if st.button(f"Restore {name} (quarantined {when})"):
            del q[name]
            st.rerun()
