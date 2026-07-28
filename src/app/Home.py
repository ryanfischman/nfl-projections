"""2026 NFL Fantasy Projections — Streamlit home."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.data import baseline_ranked, ensure_session_defaults, load_meta, require_projections, show_df
from src.scoring import list_presets

st.set_page_config(
    page_title="NFL 2026 Projections",
    page_icon="🏈",
    layout="wide",
)

ensure_session_defaults()

st.title("2026 NFL Fantasy Projections")
st.write(
    "Season-long player projections from historical performance and coaching tendencies, "
    "with fantasy scoring, VBD rankings, and a scenario lab for what-if tweaks."
)

if not require_projections():
    st.code("python scripts/build_projections.py", language="bash")
    st.stop()

ranked = baseline_ranked()
meta = load_meta()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Players", len(ranked))
c2.metric("Teams", ranked["team"].nunique() if not ranked.empty else 0)
c3.metric("Scoring", st.session_state.scoring_preset.replace("_", " ").title())
c4.metric("Scenario edits", len(st.session_state.scenario.adjustments))

st.subheader("Top 25 by VBD")
preset_labels = list_presets()
st.caption(f"Current preset: {preset_labels.get(st.session_state.scoring_preset, st.session_state.scoring_preset)}")

show = ranked.head(25)[
    [c for c in ["overall_rank", "pos_rank", "player_name", "team", "position", "fpts", "fpts_pg", "vbd", "confidence"] if c in ranked.columns]
]
show_df(show)

if meta.get("warnings"):
    with st.expander(f"Build warnings ({len(meta['warnings'])})"):
        for w in meta["warnings"]:
            st.write(f"- {w}")

if meta.get("issues"):
    with st.expander(f"Build issues ({len(meta['issues'])})", expanded=True):
        for i in meta["issues"]:
            st.error(i)

st.info(
    "Use the sidebar pages: **Projections**, **Rankings**, **Player Compare**, **Scenario Lab**, and **Scoring Setup**."
)