"""Raw projection explorer."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.data import adjusted_projections, ensure_session_defaults, require_projections, show_df

st.set_page_config(page_title="Projections", layout="wide")
ensure_session_defaults()
st.title("Projections")

if not require_projections():
    st.stop()

df = adjusted_projections()
positions = st.multiselect(
    "Positions",
    sorted(df["position"].astype(str).unique()),
    default=list(sorted(df["position"].astype(str).unique())),
)
teams = st.multiselect("Teams", sorted(df["team"].dropna().astype(str).unique()))
query = st.text_input("Search player")

view = df[df["position"].isin(positions)].copy()
if teams:
    view = view[view["team"].isin(teams)]
if query:
    view = view[view["player_name"].str.contains(query, case=False, na=False)]

cols = [
    "player_name",
    "team",
    "position",
    "games",
    "pass_yards",
    "pass_tds",
    "interceptions",
    "rush_yards",
    "rush_tds",
    "targets",
    "receptions",
    "rec_yards",
    "rec_tds",
    "targets_share",
    "confidence",
]
show_df(view[[c for c in cols if c in view.columns]].sort_values(["position", "player_name"]))
st.download_button(
    "Download CSV",
    view.to_csv(index=False),
    file_name="projections_filtered.csv",
    mime="text/csv",
)
