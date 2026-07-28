"""Scoring format configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.data import ensure_session_defaults
from src.scoring import SCORE_FIELDS, get_preset, list_presets, load_scoring_config, merge_custom_scoring

st.set_page_config(page_title="Scoring Setup", layout="wide")
ensure_session_defaults()
st.title("Scoring Setup")

presets = list_presets()
choice = st.selectbox(
    "Preset",
    options=list(presets.keys()),
    format_func=lambda k: presets[k],
    index=list(presets.keys()).index(st.session_state.scoring_preset)
    if st.session_state.scoring_preset in presets
    else 1,
)

if st.button("Load preset"):
    st.session_state.scoring_preset = choice
    st.session_state.custom_scoring = get_preset(choice)
    st.success(f"Loaded {presets[choice]}")

st.subheader("Custom weights")
scoring = dict(st.session_state.custom_scoring)
cols = st.columns(3)
fields = [
    ("pass_yd", "Pass yards"),
    ("pass_td", "Pass TD"),
    ("pass_int", "INT"),
    ("rush_yd", "Rush yards"),
    ("rush_td", "Rush TD"),
    ("rec", "Reception"),
    ("rec_yd", "Rec yards"),
    ("rec_td", "Rec TD"),
    ("fumble_lost", "Fumble lost"),
    ("te_rec", "TE reception (optional)"),
]
for i, (key, label) in enumerate(fields):
    with cols[i % 3]:
        scoring[key] = st.number_input(label, value=float(scoring.get(key, 0.0) or 0.0), step=0.1, format="%.2f")

if st.button("Apply custom scoring", type="primary"):
    st.session_state.custom_scoring = merge_custom_scoring(get_preset(choice), scoring)
    st.session_state.scoring_preset = "custom"
    st.success("Custom scoring applied for this session.")

st.subheader("League settings (VBD)")
league = dict(st.session_state.league)
league["teams"] = st.number_input("League size", min_value=8, max_value=16, value=int(league.get("teams", 12)))
league["superflex"] = st.checkbox("Superflex / 2QB", value=bool(league.get("superflex", False)))
starters = dict(league.get("starters", {}))
s1, s2, s3, s4, s5 = st.columns(5)
starters["QB"] = s1.number_input("QB starters", 1, 2, int(starters.get("QB", 1)))
starters["RB"] = s2.number_input("RB starters", 1, 3, int(starters.get("RB", 2)))
starters["WR"] = s3.number_input("WR starters", 1, 4, int(starters.get("WR", 3)))
starters["TE"] = s4.number_input("TE starters", 1, 2, int(starters.get("TE", 1)))
starters["FLEX"] = s5.number_input("FLEX starters", 0, 3, int(starters.get("FLEX", 1)))
league["starters"] = starters
if st.button("Save league settings"):
    st.session_state.league = league
    st.success("League settings updated.")

st.json(st.session_state.custom_scoring)