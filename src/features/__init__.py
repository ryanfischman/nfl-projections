"""Feature engineering for team volume, coaching tendencies, and player opportunity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingest import normalize_team_code
from src.paths import DEFAULT_GAMES, SKILL_POSITIONS


# Recency-heavy weights: 2024-2025 dominate so aging stars don't coast on peak years.
SEASON_WEIGHTS = {
    2019: 0.02,
    2020: 0.03,
    2021: 0.05,
    2022: 0.08,
    2023: 0.12,
    2024: 0.25,
    2025: 0.45,
}


def _first_existing(df: pd.DataFrame, candidates: list[str], default=None):
    for c in candidates:
        if c in df.columns:
            return df[c]
    if default is None:
        return pd.Series(np.nan, index=df.index)
    return pd.Series(default, index=df.index)


def _weighted_mean(series: pd.Series, weights: pd.Series) -> float:
    mask = series.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(series[mask], weights=weights[mask]))


def prepare_player_season_stats(player_stats: pd.DataFrame) -> pd.DataFrame:
    df = player_stats.copy()

    # Prefer display names for readability; keep player_id as join key to rosters.gsis_id.
    if "player_display_name" in df.columns:
        df["player_name"] = df["player_display_name"]
    elif "player_name" not in df.columns and "player" in df.columns:
        df["player_name"] = df["player"]

    if "player_id" in df.columns and "gsis_id" not in df.columns:
        df["gsis_id"] = df["player_id"]

    if "recent_team" in df.columns and "team" not in df.columns:
        df["team"] = df["recent_team"]
    if "posteam" in df.columns and "team" not in df.columns:
        df["team"] = df["posteam"]
    if "player_position" in df.columns and "position" not in df.columns:
        df["position"] = df["player_position"]

    if "team" in df.columns:
        df["team"] = df["team"].map(normalize_team_code)

    if "season" not in df.columns:
        raise ValueError("player_stats missing season column")

    # Detect if data is weekly vs seasonal.
    games = _first_existing(df, ["games", "g", "gp"], default=1)
    if "week" in df.columns and games.fillna(1).median() <= 1.5:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        group_cols = [c for c in ["gsis_id", "player_id", "player_name", "season", "team", "position"] if c in df.columns]
        agg = {c: "sum" for c in num_cols if c not in ("season", "week")}
        if "week" in df.columns:
            agg["week"] = "nunique"
        df = df.groupby(group_cols, dropna=False).agg(agg).reset_index()
        if "week" in df.columns:
            df = df.rename(columns={"week": "games"})

    df["games"] = _first_existing(df, ["games", "g", "gp"], default=DEFAULT_GAMES).fillna(DEFAULT_GAMES).clip(lower=1)
    df["pass_attempts"] = _first_existing(df, ["attempts", "pass_attempts", "passing_attempts"], default=0).fillna(0)
    df["pass_yards"] = _first_existing(df, ["passing_yards", "pass_yards"], default=0).fillna(0)
    df["pass_tds"] = _first_existing(df, ["passing_tds", "pass_td", "pass_tds"], default=0).fillna(0)
    df["interceptions"] = _first_existing(df, ["interceptions", "passing_interceptions", "pass_int"], default=0).fillna(0)
    df["rush_attempts"] = _first_existing(df, ["carries", "rushing_attempts", "rush_attempts"], default=0).fillna(0)
    df["rush_yards"] = _first_existing(df, ["rushing_yards", "rush_yards"], default=0).fillna(0)
    df["rush_tds"] = _first_existing(df, ["rushing_tds", "rush_td", "rush_tds"], default=0).fillna(0)
    df["targets"] = _first_existing(df, ["targets"], default=0).fillna(0)
    df["receptions"] = _first_existing(df, ["receptions", "rec"], default=0).fillna(0)
    df["rec_yards"] = _first_existing(df, ["receiving_yards", "rec_yards"], default=0).fillna(0)
    df["rec_tds"] = _first_existing(df, ["receiving_tds", "rec_td", "rec_tds"], default=0).fillna(0)

    if {"rushing_fumbles_lost", "receiving_fumbles_lost"}.issubset(df.columns):
        df["fumbles_lost"] = (
            df["rushing_fumbles_lost"].fillna(0)
            + df["receiving_fumbles_lost"].fillna(0)
            + (df["sack_fumbles_lost"].fillna(0) if "sack_fumbles_lost" in df.columns else 0)
        )
    else:
        df["fumbles_lost"] = _first_existing(
            df, ["fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"], default=0
        ).fillna(0)

    if "position" not in df.columns:
        df["position"] = np.where(
            df["pass_attempts"] > 50,
            "QB",
            np.where(df["rush_attempts"] > df["targets"], "RB", "WR"),
        )

    df = df[df["position"].isin(SKILL_POSITIONS)].copy()
    df["season_weight"] = df["season"].map(SEASON_WEIGHTS).fillna(0.05)
    return df


def build_team_features(player_season: pd.DataFrame, coaching_staff: dict) -> pd.DataFrame:
    """Aggregate team pace / pass-rush rates with coaching-tendency blend."""
    team_season = (
        player_season.groupby(["season", "team"], dropna=False)
        .agg(
            pass_attempts=("pass_attempts", "sum"),
            rush_attempts=("rush_attempts", "sum"),
            targets=("targets", "sum"),
            pass_tds=("pass_tds", "sum"),
            rush_tds=("rush_tds", "sum"),
            games=("games", "max"),
        )
        .reset_index()
    )
    team_season = team_season[team_season["team"].notna()].copy()
    team_season["plays"] = team_season["pass_attempts"] + team_season["rush_attempts"]
    team_season["pass_rate"] = np.where(
        team_season["plays"] > 0,
        team_season["pass_attempts"] / team_season["plays"],
        0.58,
    )
    team_season["plays_per_game"] = team_season["plays"] / team_season["games"].clip(lower=1)
    team_season["pass_att_per_game"] = team_season["pass_attempts"] / team_season["games"].clip(lower=1)
    team_season["rush_att_per_game"] = team_season["rush_attempts"] / team_season["games"].clip(lower=1)
    team_season["targets_per_game"] = team_season["targets"] / team_season["games"].clip(lower=1)
    team_season["season_weight"] = team_season["season"].map(SEASON_WEIGHTS).fillna(0.05)

    rows = []
    staff = (coaching_staff or {}).get("teams", {})
    # YAML can coerce NO -> False; normalize keys to strings.
    staff = {("NO" if k is False else str(k)): v for k, v in staff.items()}
    teams = sorted(
        {
            str(t)
            for t in list(team_season["team"].dropna().unique()) + list(staff.keys())
            if t is not None and t is not True and t is not False
        }
    )

    for team in teams:
        hist = team_season[team_season["team"] == team]
        source_team = staff.get(team, {}).get("tendency_source_team") or team
        source_team = normalize_team_code(source_team) or team
        source = team_season[team_season["team"] == source_team]
        use = source if len(source) else hist

        if use.empty:
            league = team_season
            row = {
                "team": team,
                "plays_per_game": _weighted_mean(league["plays_per_game"], league["season_weight"]),
                "pass_rate": _weighted_mean(league["pass_rate"], league["season_weight"]),
                "pass_att_per_game": np.nan,
                "rush_att_per_game": np.nan,
                "targets_per_game": np.nan,
                "hc": staff.get(team, {}).get("hc"),
                "oc": staff.get(team, {}).get("oc"),
                "tendency_source_team": source_team,
                "confidence": "low",
            }
        else:
            team_ppg = _weighted_mean(hist["plays_per_game"], hist["season_weight"]) if len(hist) else np.nan
            src_ppg = _weighted_mean(use["plays_per_game"], use["season_weight"])
            team_pr = _weighted_mean(hist["pass_rate"], hist["season_weight"]) if len(hist) else np.nan
            src_pr = _weighted_mean(use["pass_rate"], use["season_weight"])

            plays = np.nanmean([team_ppg, src_ppg]) if not np.isnan(team_ppg) else src_ppg
            if source_team != team and not np.isnan(team_pr):
                pass_rate = 0.4 * team_pr + 0.6 * src_pr
            else:
                pass_rate = src_pr if not np.isnan(src_pr) else team_pr

            clipped = float(np.clip(pass_rate, 0.40, 0.75))
            row = {
                "team": team,
                "plays_per_game": float(plays),
                "pass_rate": clipped,
                "pass_att_per_game": float(plays * clipped),
                "rush_att_per_game": float(plays * (1 - clipped)),
                "targets_per_game": float(plays * clipped * 0.97),
                "hc": staff.get(team, {}).get("hc"),
                "oc": staff.get(team, {}).get("oc"),
                "tendency_source_team": source_team,
                "confidence": "medium" if source_team != team else "high",
            }
        rows.append(row)

    out = pd.DataFrame(rows)
    for col in ["plays_per_game", "pass_rate", "pass_att_per_game", "rush_att_per_game", "targets_per_game"]:
        out[col] = out[col].fillna(out[col].mean())
    return out


def _history_by_player(player_season: pd.DataFrame) -> pd.DataFrame:
    df = player_season.copy()
    df["pass_att_pg"] = df["pass_attempts"] / df["games"]
    df["rush_att_pg"] = df["rush_attempts"] / df["games"]
    df["targets_pg"] = df["targets"] / df["games"]
    df["rec_pg"] = df["receptions"] / df["games"]
    df["ypa"] = np.where(df["pass_attempts"] > 0, df["pass_yards"] / df["pass_attempts"], np.nan)
    df["ypc"] = np.where(df["rush_attempts"] > 0, df["rush_yards"] / df["rush_attempts"], np.nan)
    df["ypt"] = np.where(df["targets"] > 0, df["rec_yards"] / df["targets"], np.nan)
    df["catch_rate"] = np.where(df["targets"] > 0, df["receptions"] / df["targets"], np.nan)
    df["pass_td_rate"] = np.where(df["pass_attempts"] > 0, df["pass_tds"] / df["pass_attempts"], np.nan)
    df["rush_td_rate"] = np.where(df["rush_attempts"] > 0, df["rush_tds"] / df["rush_attempts"], np.nan)
    df["rec_td_rate"] = np.where(df["targets"] > 0, df["rec_tds"] / df["targets"], np.nan)
    df["int_rate"] = np.where(df["pass_attempts"] > 0, df["interceptions"] / df["pass_attempts"], np.nan)

    # Clip absurd small-sample efficiency before aggregating.
    df["ypc"] = df["ypc"].clip(-1, 12)
    df["ypa"] = df["ypa"].clip(3, 12)
    df["ypt"] = df["ypt"].clip(0, 20)

    pos_means = (
        df.groupby("position")
        .agg(
            ypa=("ypa", "mean"),
            ypc=("ypc", "mean"),
            ypt=("ypt", "mean"),
            catch_rate=("catch_rate", "mean"),
            pass_td_rate=("pass_td_rate", "mean"),
            rush_td_rate=("rush_td_rate", "mean"),
            rec_td_rate=("rec_td_rate", "mean"),
            int_rate=("int_rate", "mean"),
        )
        .rename(columns=lambda c: f"pos_{c}")
    )

    key = "gsis_id" if "gsis_id" in df.columns else "player_name"
    rows = []
    for pid, group in df.groupby(key, dropna=False):
        if pid is None or (isinstance(pid, float) and np.isnan(pid)):
            continue
        w = group["season_weight"] * np.log1p(group["games"])
        pos = group["position"].mode().iloc[0] if len(group["position"].mode()) else group["position"].iloc[0]
        sample_games = float(group["games"].sum())
        name = group.sort_values("season").iloc[-1]["player_name"]
        last_season = int(group["season"].max())
        recent = group[group["season"] >= last_season - 1]

        def wm(col: str) -> float:
            return _weighted_mean(group[col], w)

        def recent_mean(col: str) -> float:
            if recent.empty:
                return wm(col)
            rw = recent["season_weight"] * np.log1p(recent["games"])
            val = _weighted_mean(recent[col], rw)
            return val if not np.isnan(val) else wm(col)

        def blend_opp(col: str) -> float:
            """Blend career and last-2-season rates; prefer recent form."""
            career = wm(col)
            late = recent_mean(col)
            if np.isnan(career) and np.isnan(late):
                return float("nan")
            if np.isnan(career):
                return late
            if np.isnan(late):
                return career
            # Dual-threat QBs: don't let one injury/down year erase rushing identity.
            if col == "rush_att_pg" and pos == "QB" and career >= 5.0:
                return 0.55 * career + 0.45 * late
            # Mean-revert elite volume: last-year hogs regress toward career baseline.
            if col == "targets_pg" and pos in {"WR", "TE"} and career >= 6.5:
                return 0.50 * career + 0.50 * late
            if col == "rush_att_pg" and pos == "RB" and career >= 11.0:
                return 0.50 * career + 0.50 * late
            return 0.35 * career + 0.65 * late

        rows.append(
            {
                key: pid,
                "player_name_hist": name,
                "position_hist": pos,
                "hist_games": sample_games,
                "career_targets_pg": wm("targets_pg"),
                "career_rush_att_pg": wm("rush_att_pg"),
                "pass_att_pg": blend_opp("pass_att_pg"),
                "rush_att_pg": blend_opp("rush_att_pg"),
                "targets_pg": blend_opp("targets_pg"),
                "rec_pg": blend_opp("rec_pg"),
                "ypa": wm("ypa"),
                "ypc": wm("ypc"),
                "ypt": wm("ypt"),
                "catch_rate": wm("catch_rate"),
                "pass_td_rate": wm("pass_td_rate"),
                "rush_td_rate": wm("rush_td_rate"),
                "rec_td_rate": wm("rec_td_rate"),
                "int_rate": wm("int_rate"),
                "last_team": group.sort_values("season").iloc[-1]["team"] if "team" in group.columns else None,
                "last_season": last_season,
            }
        )

    features = pd.DataFrame(rows)
    if features.empty:
        return features
    features = features.merge(pos_means, left_on="position_hist", right_index=True, how="left")

    def shrink(player_col: str, pos_col: str, n0: float = 80.0) -> pd.Series:
        n = features["hist_games"].clip(lower=1)
        return (features[player_col] * n + features[pos_col] * n0) / (n + n0)

    for col, pos_col, n0 in [
        ("ypa", "pos_ypa", 120),
        ("ypc", "pos_ypc", 60),
        ("ypt", "pos_ypt", 60),
        ("catch_rate", "pos_catch_rate", 40),
        ("pass_td_rate", "pos_pass_td_rate", 120),
        ("rush_td_rate", "pos_rush_td_rate", 60),
        ("rec_td_rate", "pos_rec_td_rate", 60),
        ("int_rate", "pos_int_rate", 120),
    ]:
        features[f"{col}_shrunk"] = shrink(col, pos_col, n0).clip(lower=0)

    features["ypc_shrunk"] = features["ypc_shrunk"].clip(1.5, 8)
    features["ypa_shrunk"] = features["ypa_shrunk"].clip(4.5, 9.5)
    features["ypt_shrunk"] = features["ypt_shrunk"].clip(3, 14)
    return features


def build_player_features(player_season: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Join historical rates onto the current roster only (no historical orphans)."""
    history = _history_by_player(player_season)
    roster = rosters.copy()
    roster["team"] = roster["team"].map(normalize_team_code)

    if "gsis_id" in roster.columns and "gsis_id" in history.columns:
        features = roster.merge(history, on="gsis_id", how="left")
    else:
        features = roster.merge(
            history,
            left_on="player_name",
            right_on="player_name_hist",
            how="left",
        )

    features["player_name"] = features["player_name"].fillna(features.get("player_name_hist"))
    features["position"] = features["position"].fillna(features.get("position_hist"))
    features["hist_games"] = features["hist_games"].fillna(0)
    years = features.get("years_exp", pd.Series(np.nan, index=features.index))
    features["years_exp"] = years
    features["is_rookie"] = years.fillna(99).eq(0)
    features = apply_aging_curves(features)
    features["confidence"] = np.where(
        features["hist_games"] >= 24,
        "high",
        np.where(features["hist_games"] >= 8, "medium", "low"),
    )
    features = features[features["position"].isin(SKILL_POSITIONS)].copy()
    features = features[features["team"].notna()].copy()
    return features.reset_index(drop=True)


def age_opportunity_factor(position: str, years_exp: float) -> float:
    """Discount opportunity for aging players; mild boost for early-prime talent."""
    ye = 0.0 if years_exp is None or (isinstance(years_exp, float) and np.isnan(years_exp)) else float(years_exp)
    if position == "RB":
        if ye <= 3:
            return 1.04
        if ye <= 5:
            return 1.0
        if ye <= 7:
            return 0.90
        if ye <= 9:
            return 0.85
        return 0.70
    if position == "TE":
        if ye <= 4:
            return 1.04
        if ye <= 7:
            return 1.0
        if ye <= 9:
            return 0.88
        if ye <= 11:
            return 0.72
        if ye <= 13:
            return 0.58
        return 0.48
    if position == "WR":
        if ye <= 4:
            return 1.04
        if ye <= 7:
            return 1.0
        if ye <= 9:
            return 0.92
        if ye <= 11:
            return 0.80
        if ye <= 13:
            return 0.68
        return 0.55
    if position == "QB":
        if ye <= 10:
            return 1.0
        if ye <= 14:
            return 0.94
        return 0.82
    return 1.0


def age_efficiency_factor(position: str, years_exp: float) -> float:
    ye = 0.0 if years_exp is None or (isinstance(years_exp, float) and np.isnan(years_exp)) else float(years_exp)
    if position == "RB":
        if ye <= 6:
            return 1.0
        if ye <= 9:
            return 0.94
        return 0.88
    if position in {"WR", "TE"}:
        if ye <= 9:
            return 1.0
        if ye <= 12:
            return 0.94
        return 0.88
    return 1.0


def age_games_factor(position: str, years_exp: float) -> float:
    """Older skill players miss more time on average."""
    ye = 0.0 if years_exp is None or (isinstance(years_exp, float) and np.isnan(years_exp)) else float(years_exp)
    if position == "RB" and ye >= 8:
        return 0.92 if ye < 10 else 0.85
    if position == "WR" and ye >= 10:
        return 0.90 if ye < 12 else 0.82
    if position == "TE" and ye >= 10:
        return 0.88 if ye < 12 else 0.78
    if position == "QB" and ye >= 15:
        return 0.90
    return 1.0


def apply_aging_curves(features: pd.DataFrame) -> pd.DataFrame:
    """Apply position-aware aging to opportunity, efficiency, and games priors."""
    out = features.copy()
    opp_cols = ["pass_att_pg", "rush_att_pg", "targets_pg", "rec_pg"]
    eff_cols = ["ypa", "ypc", "ypt", "catch_rate", "pass_td_rate", "rush_td_rate", "rec_td_rate"]
    opp_f = [
        age_opportunity_factor(pos, ye)
        for pos, ye in zip(out["position"], out.get("years_exp", pd.Series(np.nan, index=out.index)))
    ]
    eff_f = [
        age_efficiency_factor(pos, ye)
        for pos, ye in zip(out["position"], out.get("years_exp", pd.Series(np.nan, index=out.index)))
    ]
    games_f = [
        age_games_factor(pos, ye)
        for pos, ye in zip(out["position"], out.get("years_exp", pd.Series(np.nan, index=out.index)))
    ]
    out["age_opp_factor"] = opp_f
    out["age_eff_factor"] = eff_f
    out["age_games_factor"] = games_f

    for col in opp_cols:
        if col not in out.columns:
            continue
        if col == "rush_att_pg":
            # Preserve QB rushing identity longer — dual-threat value shouldn't vanish at 28-30.
            qb_mask = out["position"].eq("QB")
            out.loc[~qb_mask, col] = out.loc[~qb_mask, col] * out.loc[~qb_mask, "age_opp_factor"]
            mild = out.loc[qb_mask, "age_opp_factor"].clip(lower=0.88)
            out.loc[qb_mask, col] = out.loc[qb_mask, col] * mild
        else:
            out[col] = out[col] * out["age_opp_factor"]
    for col in eff_cols:
        if col in out.columns:
            if col in {"ypc", "rush_td_rate"}:
                qb_mask = out["position"].eq("QB")
                out.loc[~qb_mask, col] = out.loc[~qb_mask, col] * out.loc[~qb_mask, "age_eff_factor"]
                mild = out.loc[qb_mask, "age_eff_factor"].clip(lower=0.92)
                out.loc[qb_mask, col] = out.loc[qb_mask, col] * mild
            else:
                out[col] = out[col] * out["age_eff_factor"]
        shrunk = f"{col}_shrunk"
        if shrunk in out.columns:
            if col in {"ypc", "rush_td_rate"}:
                qb_mask = out["position"].eq("QB")
                out.loc[~qb_mask, shrunk] = out.loc[~qb_mask, shrunk] * out.loc[~qb_mask, "age_eff_factor"]
                mild = out.loc[qb_mask, "age_eff_factor"].clip(lower=0.92)
                out.loc[qb_mask, shrunk] = out.loc[qb_mask, shrunk] * mild
            else:
                out[shrunk] = out[shrunk] * out["age_eff_factor"]

    # Proven WR1s: mild efficiency floor so share caps don't over-penalize alpha talent.
    career_tgt = out.get("career_targets_pg", out.get("targets_pg", pd.Series(np.nan, index=out.index)))
    alpha_wr = (
        out["position"].eq("WR")
        & out["hist_games"].fillna(0).ge(24)
        & career_tgt.fillna(0).ge(6.5)
    )
    for col, factor, cap in [("ypt", 1.04, 14.0), ("ypt_shrunk", 1.04, 14.0)]:
        if col in out.columns:
            out.loc[alpha_wr, col] = (out.loc[alpha_wr, col] * factor).clip(upper=cap)
    for col in ("catch_rate", "catch_rate_shrunk"):
        if col in out.columns:
            out.loc[alpha_wr, col] = (out.loc[alpha_wr, col] * 1.02).clip(upper=0.90)

    return out


def build_features(player_stats: pd.DataFrame, rosters: pd.DataFrame, coaching_staff: dict) -> dict[str, pd.DataFrame]:
    player_season = prepare_player_season_stats(player_stats)
    team_features = build_team_features(player_season, coaching_staff)
    player_features = build_player_features(player_season, rosters)
    return {
        "player_season": player_season,
        "team_features": team_features,
        "player_features": player_features,
    }