"""Side-by-side player comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.data import adjusted_ranked, ensure_session_defaults, require_projections, show_df

st.set_page_config(page_title="Player Compare", layout="wide")
ensure_session_defaults()
st.title("Player Compare")

if not require_projections():
    st.stop()

ranked = adjusted_ranked()
query = st.text_input("Search players", placeholder="Type a name to filter")
names = ranked["player_name"].astype(str)
if query.strip():
    options = sorted({n for n in names if query.strip().lower() in n.lower()})[:80]
else:
    options = ranked.sort_values("vbd", ascending=False)["player_name"].astype(str).head(40).tolist()
    st.caption("Showing top 40 by VBD — search to find anyone.")

selected = st.multiselect("Select 2–4 players", options, default=options[:2], max_selections=4)
if len(selected) < 2:
    st.info("Pick at least two players.")
    st.stop()

subset = ranked[ranked["player_name"].isin(selected)].set_index("player_name")
stat_cols = [
    c
    for c in [
        "team",
        "position",
        "games",
        "fpts",
        "fpts_pg",
        "vbd",
        "overall_rank",
        "pos_rank",
        "pass_yards",
        "pass_tds",
        "rush_yards",
        "rush_tds",
        "targets",
        "receptions",
        "rec_yards",
        "rec_tds",
        "targets_share",
        "confidence",
    ]
    if c in subset.columns
]
show_df(subset[stat_cols].T.reset_index().rename(columns={"index": "stat"}))

chart_df = subset.reset_index()[["player_name", "fpts"]].set_index("player_name")
st.bar_chart(chart_df)
