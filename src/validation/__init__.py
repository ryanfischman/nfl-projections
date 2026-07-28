"""Projection sanity checks and optional backtest helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


NEGATIVE_STAT_COLS = [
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
    "games",
]


def validate_projections(proj: pd.DataFrame) -> list[dict[str, Any]]:
    """Return structured issues for the current projection schema."""
    issues: list[dict[str, Any]] = []
    if proj.empty:
        return [{"level": "error", "message": "Projection frame is empty"}]

    for col in NEGATIVE_STAT_COLS:
        if col in proj.columns and (proj[col] < -1e-6).any():
            issues.append({"level": "error", "message": f"Negative values in {col}"})

    if "games" in proj.columns:
        if proj["games"].gt(17).any() or proj["games"].lt(0).any():
            issues.append({"level": "error", "message": "Games played outside 0-17"})

    if "position" in proj.columns:
        if proj["position"].isna().any():
            issues.append({"level": "error", "message": "Missing positions"})
        unexpected = set(proj["position"].dropna().unique()) - {"QB", "RB", "WR", "TE"}
        if unexpected:
            issues.append(
                {
                    "level": "error",
                    "message": f"Unexpected positions present: {sorted(unexpected)}",
                }
            )

    has_team_pos = {"team", "position"}.issubset(proj.columns)
    if has_team_pos and "targets_share" in proj.columns:
        for team, g in proj.groupby("team"):
            skill = g[g["position"] != "QB"]
            if skill.empty:
                continue
            tgt = float(skill["targets_share"].fillna(0).sum())
            if tgt < 0.75 or tgt > 1.15:
                issues.append(
                    {
                        "level": "warn",
                        "message": f"{team} target shares sum to {tgt:.2f} (expected ~0.85-1.0)",
                    }
                )
            top = float(skill["targets_share"].fillna(0).max())
            if top > 0.40:
                issues.append(
                    {
                        "level": "warn",
                        "message": f"{team} top target share {top:.0%} looks extreme",
                    }
                )

    if has_team_pos and "team_pass_att" in proj.columns:
        for team, g in proj.groupby("team"):
            pass_att = float(g["team_pass_att"].iloc[0])
            if pass_att > 750 or pass_att < 350:
                issues.append(
                    {
                        "level": "warn",
                        "message": f"{team} pass attempts {pass_att:.0f} outside typical bounds",
                    }
                )
    elif has_team_pos and "pass_attempts" in proj.columns:
        for team, g in proj.groupby("team"):
            pass_att = float(g.loc[g["position"] == "QB", "pass_attempts"].sum())
            if pass_att > 750 or pass_att < 350:
                issues.append(
                    {
                        "level": "warn",
                        "message": f"{team} QB pass attempts {pass_att:.0f} outside typical bounds",
                    }
                )

    return issues


def issue_messages(issues: list[dict[str, Any]], *, level: str | None = None) -> list[str]:
    out = []
    for issue in issues:
        if level and issue.get("level") != level:
            continue
        out.append(str(issue.get("message", "")))
    return [m for m in out if m]


def simple_backtest_metrics(projected: pd.DataFrame, actual: pd.DataFrame) -> dict[str, float]:
    """Compare projected vs actual season totals for overlapping players."""
    key = (
        "gsis_id"
        if "gsis_id" in projected.columns
        and "gsis_id" in actual.columns
        and projected["gsis_id"].notna().any()
        else "player_name"
    )
    if key not in actual.columns:
        raise ValueError(f"actual frame missing join key '{key}'")
    cols = [
        c
        for c in [
            "pass_yards",
            "rush_yards",
            "rec_yards",
            "receptions",
            "pass_tds",
            "rush_tds",
            "rec_tds",
        ]
        if c in projected.columns and c in actual.columns
    ]
    left = projected[[key, *cols]].drop_duplicates(subset=[key], keep="first")
    right = actual[[key, *cols]].drop_duplicates(subset=[key], keep="first")
    merged = left.merge(right, on=key, suffixes=("_proj", "_act"), validate="one_to_one")
    metrics = {"n_players": float(len(merged))}
    for c in cols:
        err = merged[f"{c}_proj"] - merged[f"{c}_act"]
        metrics[f"mae_{c}"] = float(np.mean(np.abs(err))) if len(err) else float("nan")
    return metrics
