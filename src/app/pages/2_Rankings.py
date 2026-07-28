"""Fantasy rankings with VBD and smart positional tiers."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.data import adjusted_ranked, baseline_ranked, ensure_session_defaults, require_projections, show_df
from src.scenarios import compare_scenarios
from src.scoring import replacement_ranks, tier_summary

st.set_page_config(page_title="Rankings", layout="wide")
ensure_session_defaults()
st.title("Fantasy Rankings")

if not require_projections():
    st.stop()

base = baseline_ranked()
adj = adjusted_ranked()

with st.expander("What is VBD?", expanded=False):
    ranks = replacement_ranks(st.session_state.league)
    st.markdown(
        f"""
**VBD (Value-Based Drafting) = player fantasy points − replacement-level points at that position.**

Replacement level is the last starter you’d reasonably expect in your league settings
(currently QB{ranks['QB']}, RB{ranks['RB']}, WR{ranks['WR']}, TE{ranks['TE']}).

- Raw **FPTS** rewards high-volume positions (usually QB).
- **VBD** asks: *how much better is this player than the free/late-round alternative at his position?*
- That’s why an elite TE/RB can outrank a QB who scores more total points.

**Smart tiers** split each position where VBD drops sharply (absolute cliff or ~12% relative drop).
Players with VBD ≤ 0 fall into a terminal bench/streamer tier.
"""
    )

positions = st.multiselect("Positions", ["QB", "RB", "WR", "TE"], default=["QB", "RB", "WR", "TE"])
view_mode = st.radio("View", ["Flat rankings", "Positional tiers", "Overall tiers"], horizontal=True)
sort_by = st.selectbox("Sort by", ["vbd", "fpts", "fpts_pg", "overall_rank", "pos_tier", "tier"])

view = adj[adj["position"].isin(positions)].copy()
if sort_by in {"overall_rank", "pos_tier", "tier"}:
    view = view.sort_values([sort_by, "vbd"], ascending=[True, False])
else:
    view = view.sort_values(sort_by, ascending=False)

cols = [
    "overall_rank",
    "tier",
    "pos_rank",
    "pos_tier",
    "player_name",
    "team",
    "position",
    "fpts",
    "fpts_pg",
    "vbd",
    "replacement_fpts",
    "receptions",
    "rec_yards",
    "rush_yards",
    "pass_yards",
    "confidence",
]

if view_mode == "Positional tiers":
    summary = tier_summary(view)
    st.subheader("Positional tier board")
    show_df(summary)
    for pos in positions:
        pos_view = view[view["position"] == pos]
        if pos_view.empty:
            continue
        st.markdown(f"### {pos}")
        for tier_num, g in pos_view.groupby("pos_tier", sort=True):
            g = g.sort_values("vbd", ascending=False)
            label = f"{pos} Tier {int(tier_num)}"
            if float(g["vbd"].max()) <= 0:
                label += " (bench / streamers)"
            with st.expander(f"{label} · {len(g)} players · VBD {g['vbd'].max():.1f} → {g['vbd'].min():.1f}", expanded=int(tier_num) <= 3):
                show_df(g[[c for c in cols if c in g.columns]])
elif view_mode == "Overall tiers":
    st.subheader("Overall draft tiers (by VBD cliffs)")
    for tier_num, g in view.groupby("tier", sort=True):
        g = g.sort_values("vbd", ascending=False)
        with st.expander(
            f"Overall Tier {int(tier_num)} · {len(g)} players · VBD {g['vbd'].max():.1f} → {g['vbd'].min():.1f}",
            expanded=int(tier_num) <= 4,
        ):
            show_df(g[[c for c in cols if c in g.columns]])
else:
    show_df(view[[c for c in cols if c in view.columns]])

if st.session_state.scenario.adjustments:
    st.subheader("Baseline vs scenario deltas")
    cmp = compare_scenarios(base, adj)
    cmp = cmp[cmp["position"].isin(positions)]
    show_df(
        cmp.head(40)[
            [
                c
                for c in [
                    "player_name",
                    "team",
                    "position",
                    "fpts_base",
                    "fpts_adj",
                    "fpts_delta",
                    "rank_delta",
                    "vbd_delta",
                ]
                if c in cmp.columns
            ]
        ]
    )

st.download_button(
    "Download rankings CSV",
    view.to_csv(index=False),
    file_name="rankings.csv",
    mime="text/csv",
)
