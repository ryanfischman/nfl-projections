"""Data ingestion from nflverse via nflreadpy with local parquet cache."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

from src.paths import (
    COACHING_STAFF_PATH,
    DATA_RAW,
    HISTORY_SEASONS,
    ROSTER_OVERRIDES_PATH,
    SKILL_POSITIONS,
    TARGET_SEASON,
)

TEAM_CODE_MAP = {
    "LA": "LAR",
    "LAR": "LAR",
    "LAC": "LAC",
    "JAC": "JAX",
    "JAX": "JAX",
    "WSH": "WAS",
    "WAS": "WAS",
    "STL": "LAR",
    "SD": "LAC",
    "OAK": "LV",
}


def normalize_team_code(team) -> str | None:
    if team is None or (isinstance(team, float) and pd.isna(team)):
        return None
    if team is False:
        return "NO"
    code = str(team).strip().upper()
    return TEAM_CODE_MAP.get(code, code)


def _to_pandas(df) -> pd.DataFrame:
    if isinstance(df, pd.DataFrame):
        return df
    return df.to_pandas()


def _cache_path(name: str) -> Path:
    return DATA_RAW / f"{name}.parquet"


def _write_cache(name: str, df: pd.DataFrame) -> pd.DataFrame:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = _cache_path(name)
    df.to_parquet(path, index=False)
    return df


def _read_cache(name: str) -> pd.DataFrame | None:
    path = _cache_path(name)
    if path.exists():
        return pd.read_parquet(path)
    return None


def load_or_fetch(
    name: str,
    fetch_fn,
    *,
    force: bool = False,
) -> pd.DataFrame:
    if not force:
        cached = _read_cache(name)
        if cached is not None:
            return cached
    df = _to_pandas(fetch_fn())
    return _write_cache(name, df)


def fetch_player_stats(seasons: Iterable[int] | None = None, force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    seasons = list(seasons or HISTORY_SEASONS)
    name = f"player_stats_{min(seasons)}_{max(seasons)}"

    def _fetch():
        # Prefer season-level summary when available.
        try:
            return nfl.load_player_stats(seasons, summary_level="reg")
        except TypeError:
            return nfl.load_player_stats(seasons)

    return load_or_fetch(name, _fetch, force=force)


def fetch_team_stats(seasons: Iterable[int] | None = None, force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    seasons = list(seasons or HISTORY_SEASONS)
    name = f"team_stats_{min(seasons)}_{max(seasons)}"

    def _fetch():
        try:
            return nfl.load_team_stats(seasons, summary_level="reg")
        except TypeError:
            return nfl.load_team_stats(seasons)

    return load_or_fetch(name, _fetch, force=force)


def fetch_rosters(season: int | None = None, force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    season = season or TARGET_SEASON
    name = f"rosters_{season}"

    def _fetch():
        try:
            return nfl.load_rosters([season])
        except Exception:
            # Fall back to current roster year if TARGET_SEASON not published yet.
            return nfl.load_rosters()

    return load_or_fetch(name, _fetch, force=force)


def fetch_players(force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    return load_or_fetch("players", lambda: nfl.load_players(), force=force)


def fetch_schedules(seasons: Iterable[int] | None = None, force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    seasons = list(seasons or HISTORY_SEASONS + [TARGET_SEASON])
    name = f"schedules_{min(seasons)}_{max(seasons)}"
    return load_or_fetch(name, lambda: nfl.load_schedules(seasons), force=force)


def fetch_snap_counts(seasons: Iterable[int] | None = None, force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    seasons = list(seasons or HISTORY_SEASONS[-3:])
    name = f"snap_counts_{min(seasons)}_{max(seasons)}"
    return load_or_fetch(name, lambda: nfl.load_snap_counts(seasons), force=force)


def fetch_depth_charts(seasons: Iterable[int] | None = None, force: bool = False) -> pd.DataFrame:
    import nflreadpy as nfl

    seasons = list(seasons or [max(HISTORY_SEASONS), TARGET_SEASON])
    name = f"depth_charts_{min(seasons)}_{max(seasons)}"

    def _fetch():
        try:
            return nfl.load_depth_charts(seasons)
        except Exception:
            return nfl.load_depth_charts([max(HISTORY_SEASONS)])

    return load_or_fetch(name, _fetch, force=force)


def load_coaching_staff(path: Path = COACHING_STAFF_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_roster_overrides(path: Path = ROSTER_OVERRIDES_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def apply_roster_overrides(rosters: pd.DataFrame) -> pd.DataFrame:
    overrides = load_roster_overrides()
    df = rosters.copy()

    exclude = set(overrides.get("exclude_players") or [])
    if exclude and "player_name" in df.columns:
        df = df[~df["player_name"].isin(exclude)].copy()
    elif exclude and "full_name" in df.columns:
        df = df[~df["full_name"].isin(exclude)].copy()

    for player in overrides.get("players") or []:
        name = player.get("player_name")
        if not name:
            continue
        name_col = "player_name" if "player_name" in df.columns else "full_name"
        mask = df[name_col] == name
        if mask.any():
            if player.get("team"):
                df.loc[mask, "team"] = player["team"]
            if player.get("position"):
                df.loc[mask, "position"] = player["position"]
        else:
            row = {
                name_col: name,
                "team": player.get("team"),
                "position": player.get("position"),
                "gsis_id": player.get("gsis_id"),
                "season": TARGET_SEASON,
            }
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    # Depth-chart overrides: lower depth_rank = more opportunity in features/models.
    name_col = "player_name" if "player_name" in df.columns else "full_name"
    if "depth_rank" not in df.columns:
        df["depth_rank"] = np.nan
    depth_chart = overrides.get("depth_chart") or {}
    for team, positions in depth_chart.items():
        if not isinstance(positions, dict):
            continue
        for pos, names in positions.items():
            if not isinstance(names, list):
                continue
            for rank, name in enumerate(names, start=1):
                mask = df[name_col] == name
                if "team" in df.columns:
                    mask = mask & (df["team"] == team)
                if "position" in df.columns:
                    mask = mask & (df["position"] == pos)
                if mask.any():
                    df.loc[mask, "depth_rank"] = float(rank)
                    if "team" in df.columns:
                        df.loc[mask, "team"] = team

    return df


def normalize_rosters(rosters: pd.DataFrame) -> pd.DataFrame:
    df = rosters.copy()
    rename = {}
    if "full_name" in df.columns and "player_name" not in df.columns:
        rename["full_name"] = "player_name"
    if "pos" in df.columns and "position" not in df.columns:
        rename["pos"] = "position"
    if "recent_team" in df.columns and "team" not in df.columns:
        rename["recent_team"] = "team"
    df = df.rename(columns=rename)

    if "position" in df.columns:
        df = df[df["position"].isin(SKILL_POSITIONS)].copy()

    keep = [c for c in ["player_name", "team", "position", "gsis_id", "birth_date", "years_exp", "status", "depth_rank"] if c in df.columns]
    df = df[keep].drop_duplicates(subset=[c for c in ["gsis_id", "player_name", "team"] if c in df.columns])
    if "team" in df.columns:
        df["team"] = df["team"].map(normalize_team_code)
    # Prefer active roster players when status exists.
    if "status" in df.columns:
        active = df["status"].astype(str).str.upper().isin(["ACT", "ACTIVE", "RES", "INA", "PUP", "NFI", "SUS"])
        # Keep all skill players on roster feeds; nflverse often marks depth as ACT.
        df = df[active | df["status"].isna()].copy()
    return df.reset_index(drop=True)


def ingest_all(force: bool = False) -> dict[str, pd.DataFrame]:
    """Fetch and cache core datasets used by the projection pipeline."""
    player_stats = fetch_player_stats(force=force)
    team_stats = fetch_team_stats(force=force)
    rosters = normalize_rosters(apply_roster_overrides(fetch_rosters(force=force)))
    players = fetch_players(force=force)
    schedules = fetch_schedules(force=force)

    try:
        snap_counts = fetch_snap_counts(force=force)
    except Exception:
        snap_counts = pd.DataFrame()

    try:
        depth_charts = fetch_depth_charts(force=force)
    except Exception:
        depth_charts = pd.DataFrame()

    meta = {
        "pulled_at": datetime.now(timezone.utc).isoformat(),
        "history_seasons": HISTORY_SEASONS,
        "target_season": TARGET_SEASON,
        "rows": {
            "player_stats": len(player_stats),
            "team_stats": len(team_stats),
            "rosters": len(rosters),
            "players": len(players),
            "schedules": len(schedules),
            "snap_counts": len(snap_counts),
            "depth_charts": len(depth_charts),
        },
    }
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    (DATA_RAW / "ingest_meta.json").write_text(json.dumps(meta, indent=2))

    return {
        "player_stats": player_stats,
        "team_stats": team_stats,
        "rosters": rosters,
        "players": players,
        "schedules": schedules,
        "snap_counts": snap_counts,
        "depth_charts": depth_charts,
        "coaching_staff": load_coaching_staff(),
    }