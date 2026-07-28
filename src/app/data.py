"""Shared Streamlit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.paths import META_PATH, PROJECTIONS_PATH, TEAM_PROJECTIONS_PATH
from src.scoring import get_preset, list_presets, load_scoring_config, merge_custom_scoring, rank_players
from src.scenarios import Scenario, apply_scenario


def _artifact_version(path: Path) -> int | None:
    return path.stat().st_mtime_ns if path.exists() else None


@st.cache_data(show_spinner=False)
def _load_projections(version: int | None) -> pd.DataFrame:
    if not PROJECTIONS_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(PROJECTIONS_PATH)


@st.cache_data(show_spinner=False)
def _load_team_projections(version: int | None) -> pd.DataFrame:
    if not TEAM_PROJECTIONS_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(TEAM_PROJECTIONS_PATH)


@st.cache_data(show_spinner=False)
def _load_meta(version: int | None) -> dict:
    if not META_PATH.exists():
        return {}
    return json.loads(META_PATH.read_text())


def load_projections() -> pd.DataFrame:
    return _load_projections(_artifact_version(PROJECTIONS_PATH))


def load_team_projections() -> pd.DataFrame:
    return _load_team_projections(_artifact_version(TEAM_PROJECTIONS_PATH))


def load_meta() -> dict:
    return _load_meta(_artifact_version(META_PATH))


def ensure_session_defaults() -> None:
    if "scoring_preset" not in st.session_state:
        st.session_state.scoring_preset = "half_ppr"
    if "custom_scoring" not in st.session_state:
        st.session_state.custom_scoring = get_preset("half_ppr")
    if "scenario" not in st.session_state:
        st.session_state.scenario = Scenario(name="session")
    if "audit_log" not in st.session_state:
        st.session_state.audit_log = []
    if "league" not in st.session_state:
        st.session_state.league = load_scoring_config().get("league_defaults", {})


def current_scoring() -> dict:
    ensure_session_defaults()
    return st.session_state.custom_scoring


def baseline_ranked() -> pd.DataFrame:
    df = load_projections()
    if df.empty:
        return df
    return rank_players(df, scoring=current_scoring(), league=st.session_state.league)


def adjusted_projections() -> pd.DataFrame:
    df = load_projections()
    if df.empty:
        return df
    scenario: Scenario = st.session_state.scenario
    if not scenario.adjustments:
        return df
    return apply_scenario(df, scenario)


def adjusted_ranked() -> pd.DataFrame:
    df = adjusted_projections()
    if df.empty:
        return df
    return rank_players(df, scoring=current_scoring(), league=st.session_state.league)


def require_projections() -> bool:
    df = load_projections()
    if df.empty:
        st.warning(
            "No projections found. Run `python scripts/build_projections.py` from the project root first."
        )
        return False
    meta = load_meta()
    if meta.get("built_at"):
        st.caption(f"Projections built at {meta['built_at']} · {meta.get('player_count', '?')} players")
    return True


def for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Convert frames to Streamlit/Arrow-safe dtypes (avoids pandas-3 segfaults)."""
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_object_dtype(series) or str(series.dtype) == "string":
            out[col] = series.map(lambda v: "" if pd.isna(v) else str(v))
        elif pd.api.types.is_bool_dtype(series):
            out[col] = series.astype(bool)
        elif pd.api.types.is_integer_dtype(series):
            out[col] = series.astype("int64")
        elif pd.api.types.is_float_dtype(series):
            out[col] = series.astype("float64")
    return out


def show_df(df: pd.DataFrame, **kwargs) -> None:
    kwargs.setdefault("hide_index", True)
    kwargs.setdefault("width", "stretch")
    # Drop deprecated alias if callers still pass it.
    kwargs.pop("use_container_width", None)
    st.dataframe(for_display(df), **kwargs)
