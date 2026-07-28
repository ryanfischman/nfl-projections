"""Scenario adjustment engine for what-if projection tweaks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import json
import re

import numpy as np
import pandas as pd
import yaml

from src.paths import DEFAULT_GAMES, SCENARIOS_DIR


AdjustmentKind = Literal[
    "team_volume",
    "player_share",
    "player_games",
    "efficiency",
]


@dataclass
class Adjustment:
    kind: AdjustmentKind
    target: str  # team code or player name
    field: str
    mode: Literal["set", "pct", "add"]
    value: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Adjustment":
        return cls(**data)


@dataclass
class Scenario:
    name: str = "baseline"
    adjustments: list[Adjustment] = field(default_factory=list)
    steal_share: bool = True  # if True, player share bumps steal from teammates

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "steal_share": self.steal_share,
            "adjustments": [a.to_dict() for a in self.adjustments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scenario":
        return cls(
            name=data.get("name", "scenario"),
            steal_share=bool(data.get("steal_share", True)),
            adjustments=[Adjustment.from_dict(a) for a in data.get("adjustments", [])],
        )


def _apply_mode(current: float, mode: str, value: float) -> float:
    if mode == "set":
        return value
    if mode == "pct":
        return current * (1 + value / 100.0)
    if mode == "add":
        return current + value
    raise ValueError(f"Unknown mode: {mode}")


def _recompute_counting_from_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    g = out["games"].clip(lower=1)

    # Prefer per-game * games when pg columns exist.
    mapping = [
        ("pass_attempts_pg", "pass_attempts"),
        ("pass_yards_pg", "pass_yards"),
        ("pass_tds_pg", "pass_tds"),
        ("interceptions_pg", "interceptions"),
        ("rush_attempts_pg", "rush_attempts"),
        ("rush_yards_pg", "rush_yards"),
        ("rush_tds_pg", "rush_tds"),
        ("targets_pg", "targets"),
        ("receptions_pg", "receptions"),
        ("rec_yards_pg", "rec_yards"),
        ("rec_tds_pg", "rec_tds"),
        ("fumbles_lost_pg", "fumbles_lost"),
    ]
    for pg, total in mapping:
        if pg in out.columns:
            out[total] = out[pg] * g
        elif total in out.columns:
            out[pg] = out[total] / g

    # Re-derive efficiency-dependent totals if opportunity changed.
    if "ypa" in out.columns:
        out["pass_yards"] = out["pass_attempts"] * out["ypa"]
        out["pass_yards_pg"] = out["pass_yards"] / g
    if "pass_td_rate" in out.columns or "ypa" in out.columns:
        # Keep TD totals proportional to attempts if pass_tds_pg exists from baseline.
        pass
    if "ypc" in out.columns:
        out["rush_yards"] = out["rush_attempts"] * out["ypc"]
        out["rush_yards_pg"] = out["rush_yards"] / g
    if "ypt" in out.columns:
        out["rec_yards"] = out["targets"] * out["ypt"]
        out["rec_yards_pg"] = out["rec_yards"] / g
    if "catch_rate" in out.columns:
        out["receptions"] = out["targets"] * out["catch_rate"]
        out["receptions_pg"] = out["receptions"] / g

    return out


def _player_mask(df: pd.DataFrame, target: str) -> pd.Series:
    """Exact name match, then literal substring fallback (never regex)."""
    mask = df["player_name"].str.lower() == target.lower()
    if not mask.any():
        mask = df["player_name"].str.lower().str.contains(target.lower(), na=False, regex=False)
    return mask


def apply_team_volume(df: pd.DataFrame, adj: Adjustment) -> pd.DataFrame:
    out = df.copy()
    mask = out["team"].str.upper() == adj.target.upper()
    if not mask.any():
        raise ValueError(f"Team not found: {adj.target}")

    field = adj.field
    if field in {"pass_rate", "team_pass_rate"}:
        current = float(out.loc[mask, "team_pass_rate"].iloc[0])
        new_rate = float(np.clip(_apply_mode(current, adj.mode, adj.value), 0.35, 0.80))
        plays = out.loc[mask, "team_plays_pg"].fillna(60)
        # Scale pass and rush opportunities proportionally to rate change.
        pass_scale = new_rate / max(current, 1e-6)
        rush_scale = (1 - new_rate) / max(1 - current, 1e-6)
        out.loc[mask, "team_pass_rate"] = new_rate
        for col in ["pass_attempts_pg", "pass_yards_pg", "pass_tds_pg", "interceptions_pg", "targets_pg", "receptions_pg", "rec_yards_pg", "rec_tds_pg"]:
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col] * pass_scale
        for col in ["rush_attempts_pg", "rush_yards_pg", "rush_tds_pg"]:
            if col in out.columns:
                # QBs keep designed rushes mostly; still scale mildly.
                out.loc[mask, col] = out.loc[mask, col] * rush_scale
        return _recompute_counting_from_rates(out)

    if field in {"pass_volume", "passing_volume", "pass_attempts"}:
        scale = None
        if adj.mode == "pct":
            scale = 1 + adj.value / 100.0
        elif adj.mode == "set":
            # Interpret as team pass attempts per game.
            current = float(out.loc[mask & out["position"].eq("QB"), "pass_attempts_pg"].sum())
            scale = adj.value / max(current, 1e-6)
        elif adj.mode == "add":
            current = float(out.loc[mask & out["position"].eq("QB"), "pass_attempts_pg"].sum())
            scale = (current + adj.value) / max(current, 1e-6)
        else:
            raise ValueError(f"Unknown mode: {adj.mode}")
        for col in ["pass_attempts_pg", "pass_yards_pg", "pass_tds_pg", "interceptions_pg", "targets_pg", "receptions_pg", "rec_yards_pg", "rec_tds_pg"]:
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col] * scale
        return _recompute_counting_from_rates(out)

    if field in {"rush_volume", "rushing_volume", "rush_attempts"}:
        if adj.mode == "pct":
            scale = 1 + adj.value / 100.0
        else:
            current = float(out.loc[mask, "rush_attempts_pg"].sum())
            target = _apply_mode(current, adj.mode, adj.value)
            scale = target / max(current, 1e-6)
        for col in ["rush_attempts_pg", "rush_yards_pg", "rush_tds_pg"]:
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col] * scale
        return _recompute_counting_from_rates(out)

    if field in {"plays", "pace", "plays_per_game"}:
        if adj.mode == "pct":
            scale = 1 + adj.value / 100.0
        else:
            current = float(out.loc[mask, "team_plays_pg"].iloc[0])
            target = _apply_mode(current, adj.mode, adj.value)
            scale = target / max(current, 1e-6)
        out.loc[mask, "team_plays_pg"] = out.loc[mask, "team_plays_pg"] * scale
        for col in [
            "pass_attempts_pg",
            "pass_yards_pg",
            "pass_tds_pg",
            "interceptions_pg",
            "rush_attempts_pg",
            "rush_yards_pg",
            "rush_tds_pg",
            "targets_pg",
            "receptions_pg",
            "rec_yards_pg",
            "rec_tds_pg",
            "fumbles_lost_pg",
        ]:
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col] * scale
        return _recompute_counting_from_rates(out)

    raise ValueError(f"Unsupported team volume field: {field}")


def apply_player_share(df: pd.DataFrame, adj: Adjustment, steal_share: bool = True) -> pd.DataFrame:
    out = df.copy()
    mask = _player_mask(out, adj.target)
    if mask.sum() != 1:
        raise ValueError(f"Player match ambiguous/not found for share edit: {adj.target}")

    idx = out.index[mask][0]
    team = out.at[idx, "team"]
    field = adj.field
    share_col = {
        "target_share": "targets_share",
        "targets_share": "targets_share",
        "rush_share": "rush_attempts_share",
        "rush_attempts_share": "rush_attempts_share",
        "pass_share": "pass_attempts_share",
        "pass_attempts_share": "pass_attempts_share",
    }.get(field)
    if not share_col or share_col not in out.columns:
        raise ValueError(f"Unsupported share field: {field}")

    current = float(out.at[idx, share_col])
    new_share = float(np.clip(_apply_mode(current, adj.mode, adj.value), 0.0, 0.45 if "target" in share_col else 0.70))
    delta = new_share - current
    out.at[idx, share_col] = new_share

    teammates = (out["team"] == team) & (out.index != idx)
    if share_col == "pass_attempts_share":
        teammates = teammates & out["position"].eq("QB")
    if share_col.startswith("targets"):
        teammates = teammates & ~out["position"].eq("QB")

    if steal_share and teammates.any() and abs(delta) > 1e-9:
        other = out.loc[teammates, share_col].astype(float)
        total_other = other.sum()
        if total_other > 0:
            out.loc[teammates, share_col] = other * (total_other - delta) / total_other
            out.loc[teammates, share_col] = out.loc[teammates, share_col].clip(lower=0)

    # Recompute opportunity totals from team totals * share.
    team_mask = out["team"] == team
    if share_col == "targets_share":
        team_targets = out.loc[team_mask & ~out["position"].eq("QB"), "targets"].sum()
        # Use current season totals as pool.
        pool = max(team_targets, 1.0)
        out.loc[team_mask & ~out["position"].eq("QB"), "targets"] = out.loc[team_mask & ~out["position"].eq("QB"), "targets_share"] * pool
        g = out.loc[team_mask, "games"].clip(lower=1)
        out.loc[team_mask, "targets_pg"] = out.loc[team_mask, "targets"] / g
        if "catch_rate" in out.columns:
            out.loc[team_mask, "receptions"] = out.loc[team_mask, "targets"] * out.loc[team_mask, "catch_rate"]
            out.loc[team_mask, "receptions_pg"] = out.loc[team_mask, "receptions"] / g
        if "ypt" in out.columns:
            out.loc[team_mask, "rec_yards"] = out.loc[team_mask, "targets"] * out.loc[team_mask, "ypt"]
            out.loc[team_mask, "rec_yards_pg"] = out.loc[team_mask, "rec_yards"] / g
        # Scale TDs with targets.
        ratio = out.loc[team_mask, "targets"] / out.loc[team_mask, "targets"].replace(0, np.nan)
        # Keep rec_td rates by using previous td/target if available.
        if "rec_tds" in out.columns and "targets" in out.columns:
            prev_rate = (df.loc[team_mask, "rec_tds"] / df.loc[team_mask, "targets"].replace(0, np.nan)).fillna(0.05)
            out.loc[team_mask, "rec_tds"] = out.loc[team_mask, "targets"] * prev_rate
            out.loc[team_mask, "rec_tds_pg"] = out.loc[team_mask, "rec_tds"] / g
    elif share_col == "rush_attempts_share":
        pool = max(out.loc[team_mask, "rush_attempts"].sum(), 1.0)
        out.loc[team_mask, "rush_attempts"] = out.loc[team_mask, "rush_attempts_share"] * pool
        g = out.loc[team_mask, "games"].clip(lower=1)
        out.loc[team_mask, "rush_attempts_pg"] = out.loc[team_mask, "rush_attempts"] / g
        if "ypc" in out.columns:
            out.loc[team_mask, "rush_yards"] = out.loc[team_mask, "rush_attempts"] * out.loc[team_mask, "ypc"]
            out.loc[team_mask, "rush_yards_pg"] = out.loc[team_mask, "rush_yards"] / g
        prev_rate = (df.loc[team_mask, "rush_tds"] / df.loc[team_mask, "rush_attempts"].replace(0, np.nan)).fillna(0.04)
        out.loc[team_mask, "rush_tds"] = out.loc[team_mask, "rush_attempts"] * prev_rate
        out.loc[team_mask, "rush_tds_pg"] = out.loc[team_mask, "rush_tds"] / g

    return out


def apply_player_games(df: pd.DataFrame, adj: Adjustment) -> pd.DataFrame:
    out = df.copy()
    mask = _player_mask(out, adj.target)
    if mask.sum() != 1:
        raise ValueError(f"Player match ambiguous/not found for games edit: {adj.target}")
    idx = out.index[mask][0]
    current = float(out.at[idx, "games"])
    new_games = float(np.clip(_apply_mode(current, adj.mode, adj.value), 0, DEFAULT_GAMES))
    # Ensure float dtypes before writing fractional season totals.
    numeric_cols = [
        "games",
        "pass_attempts",
        "pass_yards",
        "pass_tds",
        "interceptions",
        "rush_attempts",
        "rush_yards",
        "rush_tds",
        "targets",
        "receptions",
        "rec_yards",
        "rec_tds",
        "fumbles_lost",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = out[col].astype(float)
    out.at[idx, "games"] = new_games
    # Prorate totals from per-game rates.
    for total, pg in [
        ("pass_attempts", "pass_attempts_pg"),
        ("pass_yards", "pass_yards_pg"),
        ("pass_tds", "pass_tds_pg"),
        ("interceptions", "interceptions_pg"),
        ("rush_attempts", "rush_attempts_pg"),
        ("rush_yards", "rush_yards_pg"),
        ("rush_tds", "rush_tds_pg"),
        ("targets", "targets_pg"),
        ("receptions", "receptions_pg"),
        ("rec_yards", "rec_yards_pg"),
        ("rec_tds", "rec_tds_pg"),
        ("fumbles_lost", "fumbles_lost_pg"),
    ]:
        if pg in out.columns:
            out.at[idx, total] = float(out.at[idx, pg]) * new_games
    return out


def apply_efficiency(df: pd.DataFrame, adj: Adjustment) -> pd.DataFrame:
    out = df.copy()
    mask = _player_mask(out, adj.target)
    if mask.sum() != 1:
        raise ValueError(f"Player match ambiguous/not found for efficiency edit: {adj.target}")
    idx = out.index[mask][0]
    field = adj.field
    if field not in out.columns:
        raise ValueError(f"Unknown efficiency field: {field}")
    current = float(out.at[idx, field])
    out.at[idx, field] = _apply_mode(current, adj.mode, adj.value)
    # Refresh dependent totals.
    g = float(out.at[idx, "games"]) or DEFAULT_GAMES
    if field == "ypa":
        out.at[idx, "pass_yards"] = out.at[idx, "pass_attempts"] * out.at[idx, "ypa"]
        out.at[idx, "pass_yards_pg"] = out.at[idx, "pass_yards"] / g
    elif field == "ypc":
        out.at[idx, "rush_yards"] = out.at[idx, "rush_attempts"] * out.at[idx, "ypc"]
        out.at[idx, "rush_yards_pg"] = out.at[idx, "rush_yards"] / g
    elif field == "ypt":
        out.at[idx, "rec_yards"] = out.at[idx, "targets"] * out.at[idx, "ypt"]
        out.at[idx, "rec_yards_pg"] = out.at[idx, "rec_yards"] / g
    elif field == "catch_rate":
        out.at[idx, "catch_rate"] = float(np.clip(out.at[idx, "catch_rate"], 0.3, 0.95))
        out.at[idx, "receptions"] = out.at[idx, "targets"] * out.at[idx, "catch_rate"]
        out.at[idx, "receptions_pg"] = out.at[idx, "receptions"] / g
    return out


def apply_scenario(df: pd.DataFrame, scenario: Scenario) -> pd.DataFrame:
    out = df.copy()
    for adj in scenario.adjustments:
        if adj.kind == "team_volume":
            out = apply_team_volume(out, adj)
        elif adj.kind == "player_share":
            out = apply_player_share(out, adj, steal_share=scenario.steal_share)
        elif adj.kind == "player_games":
            out = apply_player_games(out, adj)
        elif adj.kind == "efficiency":
            out = apply_efficiency(out, adj)
        else:
            raise ValueError(f"Unknown adjustment kind: {adj.kind}")
    return out


def compare_scenarios(baseline: pd.DataFrame, adjusted: pd.DataFrame, key: str = "player_name") -> pd.DataFrame:
    keys = [k for k in (key, "team", "position") if k in baseline.columns and k in adjusted.columns]
    b = baseline[keys + ["fpts", "vbd", "overall_rank", "pos_rank"]].copy()
    a = adjusted[keys + ["fpts", "vbd", "overall_rank", "pos_rank"]].copy()
    merged = b.merge(a, on=keys, suffixes=("_base", "_adj"))
    merged["fpts_delta"] = merged["fpts_adj"] - merged["fpts_base"]
    merged["vbd_delta"] = merged["vbd_adj"] - merged["vbd_base"]
    merged["rank_delta"] = merged["overall_rank_base"] - merged["overall_rank_adj"]  # positive = moved up
    return merged.sort_values("fpts_delta", ascending=False).reset_index(drop=True)


def save_scenario(scenario: Scenario, path: Path | None = None) -> Path:
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    if path is None:
        slug = re.sub(r"[^a-z0-9_-]+", "_", scenario.name.strip().lower()).strip("_") or "scenario"
        path = SCENARIOS_DIR / f"{slug}.yaml"
    path = Path(path).resolve()
    scenarios_root = SCENARIOS_DIR.resolve()
    if path != scenarios_root and scenarios_root not in path.parents:
        raise ValueError(f"Scenario path escapes scenarios dir: {path}")
    with open(path, "w") as f:
        yaml.safe_dump(scenario.to_dict(), f, sort_keys=False)
    return path


def load_scenario(path: Path) -> Scenario:
    with open(path) as f:
        return Scenario.from_dict(yaml.safe_load(f) or {})


def scenario_from_json(text: str) -> Scenario:
    return Scenario.from_dict(json.loads(text))