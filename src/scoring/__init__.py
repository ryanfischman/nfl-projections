"""Fantasy scoring engine, VBD, and smart draft tiers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.paths import SCORING_PRESETS_PATH

SCORE_FIELDS = [
    "pass_yd",
    "pass_td",
    "pass_int",
    "rush_yd",
    "rush_td",
    "rec",
    "rec_yd",
    "rec_td",
    "fumble_lost",
    "two_pt",
    "te_rec",
]

# Absolute VBD gap (season points) that usually starts a new positional tier.
# Tuned for 12-team half-PPR season-long projections.
DEFAULT_POS_TIER_GAPS = {
    "QB": 15.0,
    "RB": 14.0,
    "WR": 16.0,
    "TE": 12.0,
}
DEFAULT_OVERALL_TIER_GAP = 14.0
DEFAULT_RELATIVE_GAP = 0.18  # break on relative drop only for meaningful cliffs
MAX_POS_TIER_SIZE = {"QB": 6, "RB": 8, "WR": 8, "TE": 6}
MAX_OVERALL_TIER_SIZE = 10


def load_scoring_config(path: Path = SCORING_PRESETS_PATH) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def get_preset(name: str, config: dict[str, Any] | None = None) -> dict[str, float]:
    config = config or load_scoring_config()
    if name not in config:
        raise KeyError(f"Unknown scoring preset: {name}")
    preset = {k: v for k, v in config[name].items() if k != "label"}
    return preset


def list_presets(config: dict[str, Any] | None = None) -> dict[str, str]:
    config = config or load_scoring_config()
    return {
        k: v.get("label", k)
        for k, v in config.items()
        if k != "league_defaults" and isinstance(v, dict) and "pass_yd" in v
    }


def score_players(df: pd.DataFrame, scoring: dict[str, float]) -> pd.DataFrame:
    out = df.copy()

    def _col(name: str, default: float = 0.0) -> pd.Series:
        if name in out.columns:
            return out[name].fillna(default).astype(float)
        return pd.Series(default, index=out.index, dtype=float)

    receptions = _col("receptions")
    rec_points = receptions * scoring.get("rec", 0.0)
    if scoring.get("te_rec") is not None:
        te_mask = out["position"].eq("TE")
        rec_points = rec_points.copy()
        rec_points.loc[te_mask] = receptions.loc[te_mask] * scoring["te_rec"]

    out["fpts"] = (
        _col("pass_yards") * scoring.get("pass_yd", 0.0)
        + _col("pass_tds") * scoring.get("pass_td", 0.0)
        + _col("interceptions") * scoring.get("pass_int", 0.0)
        + _col("rush_yards") * scoring.get("rush_yd", 0.0)
        + _col("rush_tds") * scoring.get("rush_td", 0.0)
        + rec_points
        + _col("rec_yards") * scoring.get("rec_yd", 0.0)
        + _col("rec_tds") * scoring.get("rec_td", 0.0)
        + _col("fumbles_lost") * scoring.get("fumble_lost", 0.0)
    )
    games = _col("games", 17.0).replace(0, 17).fillna(17.0)
    out["fpts_pg"] = out["fpts"] / games
    return out


def replacement_ranks(league: dict[str, Any] | None = None) -> dict[str, int]:
    """Approximate replacement-level ranks by position for VBD."""
    league = league or load_scoring_config().get("league_defaults", {})
    teams = int(league.get("teams", 12))
    starters = league.get("starters", {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1})
    flex = int(starters.get("FLEX", 1))
    superflex = bool(league.get("superflex", False))

    # Rough flex distribution historically: ~45% RB, ~45% WR, ~10% TE.
    return {
        "QB": teams * (int(starters.get("QB", 1)) + (1 if superflex else 0)) + 1,
        "RB": teams * int(starters.get("RB", 2)) + round(teams * flex * 0.45) + 1,
        "WR": teams * int(starters.get("WR", 3)) + round(teams * flex * 0.45) + 1,
        "TE": teams * int(starters.get("TE", 1)) + round(teams * flex * 0.10) + 1,
    }


def add_vbd(df: pd.DataFrame, league: dict[str, Any] | None = None) -> pd.DataFrame:
    """
    Value-Based Drafting (VBD):

    VBD = player fantasy points − replacement-level fantasy points at that position.

    Replacement level is the Nth player at the position in a typical league, where N is
    roughly the last starter you could expect to start weekly (including flex share):
      - 12-team, 1QB → QB13
      - 12-team, 2RB + flex → ~RB29
      - 12-team, 3WR + flex → ~WR41
      - 12-team, 1TE + flex → ~TE13

    Why it matters: raw FPTS favors high-scoring positions (QB). VBD asks how much
    *extra* a player is worth versus the easily available alternative at his position,
    so scarce elite TEs/RBs can rank ahead of replaceable QBs.
    """
    out = df.copy()
    if "fpts" not in out.columns:
        raise ValueError("fpts required before VBD")
    ranks = replacement_ranks(league)
    replacement_pts = {}
    for pos, rank in ranks.items():
        subset = out.loc[out["position"] == pos, "fpts"].sort_values(ascending=False)
        if subset.empty:
            replacement_pts[pos] = 0.0
        else:
            idx = min(max(rank - 1, 0), len(subset) - 1)
            replacement_pts[pos] = float(subset.iloc[idx])
    out["replacement_fpts"] = out["position"].map(replacement_pts).astype(float).fillna(0.0)
    out["vbd"] = out["fpts"] - out["replacement_fpts"]
    out["pos_rank"] = out.groupby("position")["fpts"].rank(ascending=False, method="min").astype(int)
    # Draft order follows VBD (positional scarcity), not raw fantasy points.
    out["overall_rank"] = out["vbd"].rank(ascending=False, method="min").astype(int)
    return out


def _tier_break(gap: float, prior_value: float, abs_gap: float, rel_gap: float) -> bool:
    if gap <= 0:
        return False
    if gap >= abs_gap:
        return True
    # Relative cliffs only count when the absolute drop is still meaningful.
    if gap >= abs_gap * 0.55 and prior_value > 0 and (gap / prior_value) >= rel_gap:
        return True
    return False


def _assign_group_tiers(
    values: pd.Series,
    *,
    abs_gap: float,
    rel_gap: float = DEFAULT_RELATIVE_GAP,
    replacement_cutoff: float = 0.0,
    max_tier_size: int | None = None,
) -> pd.Series:
    """
    Gap-based tiers on an already-sorted descending value series.
    Players at/under replacement_cutoff are pushed into the final 'bench' tier.
    Oversized tiers are split on their largest internal gap.
    """
    tiers = pd.Series(index=values.index, dtype=int)
    if values.empty:
        return tiers

    starter_idx = [i for i in values.index if float(values.loc[i]) > replacement_cutoff]
    bench_idx = [i for i in values.index if float(values.loc[i]) <= replacement_cutoff]

    # Initial cliff-based assignment.
    raw_groups: list[list] = []
    current: list = []
    prev_val = None
    for idx in starter_idx:
        val = float(values.loc[idx])
        if current and prev_val is not None and _tier_break(prev_val - val, prev_val, abs_gap, rel_gap):
            raw_groups.append(current)
            current = []
        current.append(idx)
        prev_val = val
    if current:
        raw_groups.append(current)

    # Split fat tiers on the biggest internal cliff so boards stay draftable.
    final_groups: list[list] = []
    for group in raw_groups:
        final_groups.extend(_split_large_group(group, values, max_tier_size=max_tier_size))

    for tier_num, group in enumerate(final_groups, start=1):
        for idx in group:
            tiers.loc[idx] = tier_num

    bench_tier = (len(final_groups) + 1) if final_groups else 1
    for idx in bench_idx:
        tiers.loc[idx] = bench_tier
    return tiers.astype(int)


def _split_large_group(
    group: list,
    values: pd.Series,
    *,
    max_tier_size: int | None,
) -> list[list]:
    if not group:
        return []
    if max_tier_size is None or len(group) <= max_tier_size:
        return [group]

    # Find the largest internal gap that yields two non-empty chunks with
    # reasonable sizes (avoid splitting off a singleton unless necessary).
    gaps = []
    for i in range(1, len(group)):
        left = float(values.loc[group[i - 1]])
        right = float(values.loc[group[i]])
        gaps.append((left - right, i))
    gaps.sort(reverse=True)

    for _, split_at in gaps:
        left, right = group[:split_at], group[split_at:]
        if not left or not right:
            continue
        # Prefer splits that don't create awkward 1-player crumbs when avoidable.
        if len(group) > max_tier_size + 2 and (len(left) == 1 or len(right) == 1):
            continue
        return _split_large_group(left, values, max_tier_size=max_tier_size) + _split_large_group(
            right, values, max_tier_size=max_tier_size
        )

    # Fallback: hard chunk by size.
    return [group[i : i + max_tier_size] for i in range(0, len(group), max_tier_size)]


def assign_smart_tiers(
    df: pd.DataFrame,
    *,
    value_col: str = "vbd",
    pos_gaps: dict[str, float] | None = None,
    overall_gap: float = DEFAULT_OVERALL_TIER_GAP,
    relative_gap: float = DEFAULT_RELATIVE_GAP,
) -> pd.DataFrame:
    """
    Build positional and overall tiers from VBD cliffs.

    A new tier starts when the drop to the next player is large in absolute points
    *or* large as a share of the previous player's value. Players with VBD <= 0 are
    grouped into a terminal bench/streamer tier.
    """
    if value_col not in df.columns:
        raise ValueError(f"{value_col} required for tiers")
    out = df.copy()
    gaps = {**DEFAULT_POS_TIER_GAPS, **(pos_gaps or {})}

    out["pos_tier"] = 0
    out["tier"] = 0
    for pos, group in out.groupby("position", sort=False):
        ordered = group.sort_values([value_col, "fpts"], ascending=False)
        pos_tiers = _assign_group_tiers(
            ordered[value_col],
            abs_gap=float(gaps.get(pos, 10.0)),
            rel_gap=relative_gap,
            replacement_cutoff=0.0,
            max_tier_size=MAX_POS_TIER_SIZE.get(pos),
        )
        out.loc[pos_tiers.index, "pos_tier"] = pos_tiers

    overall_ordered = out.sort_values([value_col, "fpts"], ascending=False)
    overall_tiers = _assign_group_tiers(
        overall_ordered[value_col],
        abs_gap=overall_gap,
        rel_gap=relative_gap,
        replacement_cutoff=0.0,
        max_tier_size=MAX_OVERALL_TIER_SIZE,
    )
    out.loc[overall_tiers.index, "tier"] = overall_tiers

    out["pos_tier_label"] = out["position"].astype(str) + " Tier " + out["pos_tier"].astype(int).astype(str)
    out["tier_label"] = "Overall Tier " + out["tier"].astype(int).astype(str)
    return out


def rank_players(
    df: pd.DataFrame,
    scoring: dict[str, float] | None = None,
    preset: str = "half_ppr",
    league: dict[str, Any] | None = None,
) -> pd.DataFrame:
    scoring = scoring or get_preset(preset)
    scored = score_players(df, scoring)
    ranked = add_vbd(scored, league=league)
    ranked = assign_smart_tiers(ranked)
    return ranked.sort_values(["vbd", "fpts"], ascending=False).reset_index(drop=True)


def merge_custom_scoring(base: dict[str, float], overrides: dict[str, float]) -> dict[str, float]:
    out = deepcopy(base)
    for k, v in overrides.items():
        if k in SCORE_FIELDS or k in out:
            out[k] = float(v)
    return out


def tier_summary(df: pd.DataFrame, *, position: str | None = None) -> pd.DataFrame:
    """Compact view of who sits in each positional tier."""
    view = df if position is None else df[df["position"] == position]
    if view.empty or "pos_tier" not in view.columns:
        return pd.DataFrame()
    rows = []
    for (pos, tier), g in view.groupby(["position", "pos_tier"]):
        g = g.sort_values("vbd", ascending=False)
        rows.append(
            {
                "position": pos,
                "pos_tier": int(tier),
                "n": len(g),
                "vbd_high": float(g["vbd"].max()),
                "vbd_low": float(g["vbd"].min()),
                "players": ", ".join(g["player_name"].head(8).tolist())
                + ("…" if len(g) > 8 else ""),
            }
        )
    return pd.DataFrame(rows).sort_values(["position", "pos_tier"]).reset_index(drop=True)
