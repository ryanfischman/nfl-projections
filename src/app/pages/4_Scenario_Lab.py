"""Scenario lab with sliders and natural-language commands."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.data import (
    adjusted_ranked,
    baseline_ranked,
    ensure_session_defaults,
    load_projections,
    require_projections,
    show_df,
)
from src.nlp import parse_command
from src.paths import SCENARIOS_DIR
from src.scenarios import Adjustment, Scenario, compare_scenarios, load_scenario, save_scenario


def _preview_to_state(result) -> dict:
    return {
        "ok": bool(result.ok),
        "message": result.message or "",
        "raw": result.raw or "",
        "candidates": list(result.candidates or []),
        "adjustments": [a.to_dict() for a in (result.adjustments or [])],
    }


def _preview_text(state: dict) -> str:
    if not state.get("ok"):
        msg = state.get("message") or "Could not parse"
        cands = state.get("candidates") or []
        if cands:
            msg += "\nCandidates: " + ", ".join(cands)
        return msg
    lines = [state.get("message") or "Parsed OK"]
    for adj in state.get("adjustments") or []:
        lines.append(
            f"- {adj.get('kind')}: {adj.get('target')} {adj.get('field')} "
            f"{adj.get('mode')} {adj.get('value')}"
        )
    return "\n".join(lines)


st.set_page_config(page_title="Scenario Lab", layout="wide")
ensure_session_defaults()
st.title("Scenario Lab")

if not require_projections():
    st.stop()

base_df = load_projections()
if "scenario" not in st.session_state or not isinstance(st.session_state.scenario, Scenario):
    st.session_state.scenario = Scenario(name="session")
scenario: Scenario = st.session_state.scenario

st.subheader("Natural language")
prompt = st.text_input(
    "Describe a tweak",
    placeholder="Increase Bengals passing volume by 5%",
    key="nl_prompt",
)
col_a, col_b = st.columns([1, 1])
with col_a:
    parse_clicked = st.button("Parse & preview", type="primary", key="nl_parse")
with col_b:
    clear_clicked = st.button("Clear scenario", key="nl_clear")

if clear_clicked:
    st.session_state.scenario = Scenario(name="session")
    st.session_state.audit_log = []
    st.session_state.pop("nl_preview", None)
    st.rerun()

if parse_clicked:
    try:
        result = parse_command(prompt or "", base_df)
        st.session_state["nl_preview"] = _preview_to_state(result)
    except Exception as exc:  # noqa: BLE001 - surface parser failures in UI
        st.session_state["nl_preview"] = {
            "ok": False,
            "message": f"Parse failed: {exc}",
            "raw": prompt or "",
            "candidates": [],
            "adjustments": [],
        }

preview = st.session_state.get("nl_preview")
if preview is not None:
    st.code(_preview_text(preview))
    if preview.get("ok") and preview.get("adjustments"):
        if st.button("Apply parsed adjustments", key="nl_apply"):
            for raw_adj in preview["adjustments"]:
                scenario.adjustments.append(Adjustment.from_dict(raw_adj))
            st.session_state.scenario = scenario
            st.session_state.audit_log.append(
                {"prompt": preview.get("raw"), "message": preview.get("message")}
            )
            st.session_state.pop("nl_preview", None)
            st.success("Applied.")
            st.rerun()

st.subheader("Manual team tweak")
teams = sorted({str(t) for t in base_df["team"].dropna().unique()})
team = st.selectbox("Team", teams, key="manual_team")
t1, t2, t3 = st.columns(3)
pass_pct = t1.number_input("Pass volume % change", value=0.0, step=1.0, key="pass_pct")
rush_pct = t2.number_input("Rush volume % change", value=0.0, step=1.0, key="rush_pct")
pace_pct = t3.number_input("Pace / plays % change", value=0.0, step=1.0, key="pace_pct")
if st.button("Apply team tweaks", key="apply_team"):
    added = []
    if pass_pct:
        added.append(Adjustment("team_volume", team, "pass_volume", "pct", float(pass_pct)))
    if rush_pct:
        added.append(Adjustment("team_volume", team, "rush_volume", "pct", float(rush_pct)))
    if pace_pct:
        added.append(Adjustment("team_volume", team, "pace", "pct", float(pace_pct)))
    if not added:
        st.warning("Set at least one non-zero team tweak.")
    else:
        scenario.adjustments.extend(added)
        st.session_state.scenario = scenario
        st.session_state.audit_log.append({"prompt": f"manual team {team}", "message": str(added)})
        st.rerun()

st.subheader("Manual player tweak")
player_query = st.text_input("Search player", placeholder="Start typing a name", key="player_query")
names = base_df["player_name"].dropna().astype(str)
if player_query.strip():
    q = player_query.strip().lower()
    matches = sorted({n for n in names if q in n.lower()})[:75]
else:
    # Avoid rendering a 900-option selectbox (can crash Streamlit on some macOS builds).
    matches = sorted(names.unique())[:50]
    st.caption("Showing first 50 players — type to search the full list.")

if not matches:
    st.warning("No players match that search.")
    player = None
else:
    player = st.selectbox("Player", matches, key="manual_player")

p1, p2, p3 = st.columns(3)
tgt_pct = p1.number_input("Target share % change", value=0.0, step=1.0, key="tgt_pct")
games_set = p2.number_input(
    "Games played (0 = no change)",
    min_value=0.0,
    max_value=17.0,
    value=0.0,
    step=1.0,
    key="games_set",
)
steal = p3.checkbox("Steal share from teammates", value=bool(scenario.steal_share), key="steal_share")
if steal != scenario.steal_share:
    scenario.steal_share = bool(steal)
    st.session_state.scenario = scenario

if st.button("Apply player tweaks", key="apply_player"):
    if not player:
        st.warning("Pick a player first.")
    else:
        added = []
        if tgt_pct:
            added.append(Adjustment("player_share", player, "target_share", "pct", float(tgt_pct)))
        if games_set:
            added.append(Adjustment("player_games", player, "games", "set", float(games_set)))
        if not added:
            st.warning("Set a target-share or games change.")
        else:
            scenario.adjustments.extend(added)
            st.session_state.scenario = scenario
            st.session_state.audit_log.append(
                {"prompt": f"manual player {player}", "message": str(added)}
            )
            st.rerun()

st.subheader("Active adjustments")
if not scenario.adjustments:
    st.caption("No adjustments yet — showing baseline.")
else:
    for i, adj in enumerate(scenario.adjustments):
        st.write(
            f"{i + 1}. `{adj.kind}` · **{adj.target}** · {adj.field} · {adj.mode} · {adj.value}"
        )
    name = st.text_input("Save scenario as", value="my_scenario", key="save_name")
    if st.button("Save scenario YAML", key="save_scenario"):
        scenario.name = name
        target = SCENARIOS_DIR / f"{re.sub(r'[^a-z0-9_-]+', '_', name.strip().lower()).strip('_') or 'scenario'}.yaml"
        if target.exists() and not st.session_state.get("confirm_overwrite"):
            st.warning(f"{target.name} exists. Press save again to overwrite.")
            st.session_state["confirm_overwrite"] = True
            st.stop()
        st.session_state.pop("confirm_overwrite", None)
        path = save_scenario(scenario)
        st.success(f"Saved {path}")

saved = sorted(SCENARIOS_DIR.glob("*.yaml")) if SCENARIOS_DIR.exists() else []
if saved:
    st.subheader("Load saved scenario")
    choice = st.selectbox("Scenario file", [p.name for p in saved], key="load_choice")
    if st.button("Load scenario", key="load_scenario"):
        loaded = load_scenario(SCENARIOS_DIR / choice)
        st.session_state.scenario = loaded
        st.session_state.audit_log.append(
            {
                "prompt": f"load {choice}",
                "message": f"{len(loaded.adjustments)} adjustments",
            }
        )
        st.rerun()

if scenario.adjustments:
    try:
        base = baseline_ranked()
        adj = adjusted_ranked()
        cmp = compare_scenarios(base, adj)
        st.subheader("Biggest fantasy-point movers")
        cols = [
            c
            for c in [
                "player_name",
                "team",
                "position",
                "fpts_base",
                "fpts_adj",
                "fpts_delta",
                "rank_delta",
            ]
            if c in cmp.columns
        ]
        show_df(cmp.head(25)[cols])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not compare scenarios: {exc}")

if st.session_state.get("audit_log"):
    with st.expander("Audit trail"):
        for item in st.session_state.audit_log:
            st.write(f"- {item.get('prompt')} → {item.get('message')}")
