"""Entry point. Run with: streamlit run src/dashboard.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
import medguard as mg

st.set_page_config(page_title="MedGuard Mesh", layout="wide")
page = st.navigation([
    st.Page(mg.overview, title="Overview", url_path="overview", default=True),
    st.Page(mg.devices, title="Devices", url_path="devices"),
    st.Page(mg.network, title="Network Map", url_path="network"),
    st.Page(mg.nodes, title="Nodes & Alerts", url_path="nodes"),
    st.Page(mg.response, title="Response Center", url_path="response"),
    st.Page("live.py", title="Live Simulation", url_path="live"),
])
st.sidebar.caption("Synthetic hospital. Simulated data only, not real telemetry.")
mg.scenario_picker()
page.run()
