"""2026 player and team projection engine with volume reconciliation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.paths import DEFAULT_GAMES, SKILL_POSITIONS
from src.validation import issue_messages, validate_projections as validate_projection_frame


ROOKIE_DEFAULTS = {
    "QB": {"pass_att_pg": 28.0, "rush_att_pg": 3.0, "targets_pg": 0.0, "ypa": 6.8, "ypc": 4.5, "pass_td_rate": 0.04, "rush_td_rate": 0.04, "int_rate": 0.025},
    "RB": {"pass_att_pg": 0.0, "rush_att_pg": 10.0, "targets_pg": 2.5, "ypc": 4.2, "ypt": 6.5, "catch_rate": 0.72, "rush_td_rate": 0.04, "rec_td_rate": 0.04},
    "WR": {"pass_att_pg": 0.0, "rush_att_pg": 0.2, "targets_pg": 5.5, "ypc": 4.0, "ypt": 8.0, "catch_rate": 0.62, "rush_td_rate": 0.02, "rec_td_rate": 0.055},
    "TE": {"pass_att_pg": 0.0, "rush_att_pg": 0.0, "targets_pg": 4.0, "ypc": 3.0, "ypt": 7.2, "catch_rate": 0.68, "rush_td_rate": 0.0, "rec_td_rate": 0.06},
}


def _fill_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for pos, defaults in ROOKIE_DEFAULTS.items():
        mask = out["position"] == pos
        for col, val in defaults.items():
            shrunk = f"{col}_shrunk"
            if shrunk in out.columns:
                out.loc[mask, shrunk] = out.loc[mask, shrunk].fillna(val)
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col].fillna(val)
            else:
                out.loc[mask, col] = val
            if shrunk not in out.columns:
                out.loc[mask, shrunk] = out.loc[mask, col]
    return out


def allocate_opportunity(player_features: pd.DataFrame, team_features: pd.DataFrame) -> pd.DataFrame:
    """Allocate team volume to current-roster players using historical shares."""
    players = _fill_efficiency(player_features.copy())
    teams = team_features.set_index("team")

    players["games"] = float(DEFAULT_GAMES)
    if "age_games_factor" in players.columns:
        players["games"] = (DEFAULT_GAMES * players["age_games_factor"].fillna(1.0)).clip(lower=8, upper=17)
    players["team_pass_att"] = players["team"].map(teams["pass_att_per_game"]) * DEFAULT_GAMES
    players["team_rush_att"] = players["team"].map(teams["rush_att_per_game"]) * DEFAULT_GAMES
    players["team_targets"] = players["team"].map(teams["targets_per_game"]) * DEFAULT_GAMES
    players["team_plays_pg"] = players["team"].map(teams["plays_per_game"])
    players["team_pass_rate"] = players["team"].map(teams["pass_rate"])
    players["team_confidence"] = players["team"].map(teams["confidence"])

    players["pass_att_prior"] = np.where(
        players["position"] == "QB",
        players["pass_att_pg"].fillna(0) * DEFAULT_GAMES,
        0.0,
    )
    players["rush_att_prior"] = players["rush_att_pg"].fillna(0) * DEFAULT_GAMES
    players["targets_prior"] = np.where(
        players["position"] != "QB",
        players["targets_pg"].fillna(0) * DEFAULT_GAMES,
        0.0,
    )

    # Seed unknowns carefully so practice-squad depth does not dilute stars.
    # Distinguish depth-1 (clear), listed backup (committee), and unknown depth (middle seed).
    no_hist = players["hist_games"].fillna(0).eq(0)
    rookies = players["is_rookie"].fillna(False)
    if "depth_rank" in players.columns:
        depth_known = players["depth_rank"].notna()
        depth_rank = players["depth_rank"]
    else:
        depth_known = pd.Series(False, index=players.index)
        depth_rank = pd.Series(np.nan, index=players.index)
    clear_rookie = rookies & no_hist & depth_known & depth_rank.eq(1)
    committee_rookie = rookies & no_hist & depth_known & depth_rank.gt(1)
    for pos, defaults in ROOKIE_DEFAULTS.items():
        m_clear = clear_rookie & players["position"].eq(pos)
        m_committee = committee_rookie & players["position"].eq(pos)
        m_rook = rookies & no_hist & players["position"].eq(pos) & ~m_clear & ~m_committee
        m_other = no_hist & ~rookies & players["position"].eq(pos)
        if pos == "QB":
            players.loc[m_clear, "pass_att_prior"] = defaults["pass_att_pg"] * DEFAULT_GAMES * 0.62
            players.loc[m_clear, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * 0.45
            players.loc[m_rook, "pass_att_prior"] = defaults["pass_att_pg"] * DEFAULT_GAMES * 0.55
            players.loc[m_rook, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * 0.40
            players.loc[m_committee, "pass_att_prior"] = defaults["pass_att_pg"] * DEFAULT_GAMES * 0.20
            players.loc[m_committee, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * 0.15
            players.loc[m_other, "pass_att_prior"] = defaults["pass_att_pg"] * DEFAULT_GAMES * 0.05
            players.loc[m_other, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * 0.05
        else:
            rush_seed = 0.55 if pos == "RB" else 0.15
            tgt_seed = 0.65 if pos != "RB" else 0.35
            players.loc[m_clear, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * rush_seed
            players.loc[m_clear, "targets_prior"] = defaults["targets_pg"] * DEFAULT_GAMES * tgt_seed
            players.loc[m_rook, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * (0.40 if pos == "RB" else 0.15)
            players.loc[m_rook, "targets_prior"] = defaults["targets_pg"] * DEFAULT_GAMES * (0.50 if pos != "RB" else 0.30)
            players.loc[m_committee, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * (0.28 if pos == "RB" else 0.10)
            players.loc[m_committee, "targets_prior"] = defaults["targets_pg"] * DEFAULT_GAMES * (0.35 if pos != "RB" else 0.22)
            players.loc[m_other, "rush_att_prior"] = defaults["rush_att_pg"] * DEFAULT_GAMES * 0.03
            players.loc[m_other, "targets_prior"] = defaults["targets_pg"] * DEFAULT_GAMES * 0.03

    # Concentrate opportunity toward players with real usage history (milder than before).
    # Do NOT power-transform QB rush priors — that flattens dual-threats into the same bucket.
    players["targets_prior"] = players["targets_prior"] ** 1.15
    non_qb = players["position"] != "QB"
    players.loc[non_qb, "rush_att_prior"] = players.loc[non_qb, "rush_att_prior"] ** 1.08
    players["pass_att_prior"] = players["pass_att_prior"] ** 1.08

    # QB starter concentration: prefer established volume, not small-sample rates.
    # Score = pass_att_prior * log1p(hist_games) so 6-game samples can't beat 80-game starters.
    players["pass_attempts"] = 0.0
    hist = players["hist_games"].fillna(0).clip(lower=0)
    players["qb_starter_score"] = players["pass_att_prior"].fillna(0) * np.log1p(hist)
    # Rookies with no history still compete via seeded prior * modest sample proxy.
    rook_qb = players["position"].eq("QB") & hist.eq(0) & players["is_rookie"].fillna(False)
    players.loc[rook_qb, "qb_starter_score"] = players.loc[rook_qb, "pass_att_prior"].fillna(0) * np.log1p(8)
    # Manual depth-chart overrides (depth_rank == 1) win starter role.
    if "depth_rank" in players.columns:
        depth1 = players["position"].eq("QB") & players["depth_rank"].fillna(99).eq(1)
        players.loc[depth1, "qb_starter_score"] = players.loc[depth1, "qb_starter_score"].clip(lower=1) * 1000
        # Also boost WR/RB/TE opportunity priors for listed depth chart.
        for share_col, pos_filter in [
            ("targets_prior", players["position"].isin(["WR", "TE", "RB"])),
            ("rush_att_prior", players["position"].eq("RB")),
        ]:
            boost = pos_filter & players["depth_rank"].fillna(99).le(2)
            players.loc[boost, share_col] = players.loc[boost, share_col] * np.where(
                players.loc[boost, "depth_rank"] == 1, 1.35, 1.10
            )

    for team, idx in players.groupby("team").groups.items():
        qbs = players.loc[idx]
        qbs = qbs[qbs["position"] == "QB"]
        if qbs.empty:
            continue
        scores = qbs["qb_starter_score"].fillna(0)
        priors = qbs["pass_att_prior"].fillna(0)
        if scores.sum() <= 0 and priors.sum() <= 0:
            shares = pd.Series(1.0 / len(qbs), index=qbs.index)
        else:
            ranked = scores.sort_values(ascending=False) if scores.sum() > 0 else priors.sort_values(ascending=False)
            shares = pd.Series(0.05 / max(len(qbs) - 1, 1), index=qbs.index)
            shares.loc[ranked.index[0]] = 0.90 if len(qbs) > 1 else 1.0
            if len(qbs) > 1:
                rem = ranked.iloc[1:]
                rem_priors = priors.reindex(rem.index).fillna(0)
                if rem_priors.sum() > 0:
                    shares.loc[rem.index] = 0.10 * rem_priors / rem_priors.sum()
                else:
                    shares.loc[rem.index] = 0.10 / len(rem)
            shares = shares / shares.sum()
        team_pass = float(players.loc[idx, "team_pass_att"].iloc[0])
        players.loc[qbs.index, "pass_attempts_share"] = shares
        players.loc[qbs.index, "pass_attempts"] = shares * team_pass

    # Targets among non-QBs.
    players["targets"] = 0.0
    players["targets_share"] = 0.0
    for team, idx in players.groupby("team").groups.items():
        recv = players.loc[idx]
        recv = recv[recv["position"] != "QB"]
        if recv.empty:
            continue
        priors = recv["targets_prior"].fillna(0)
        if priors.sum() <= 0:
            weights = recv["position"].map({"RB": 1.0, "WR": 2.2, "TE": 1.3}).fillna(1.0)
            shares = weights / weights.sum()
        else:
            shares = priors / priors.sum()
        # Drop tiny shares (<1.5%) and renormalize to avoid UDFA dilution.
        shares = shares.where(shares >= 0.015, 0.0)
        if shares.sum() <= 0:
            shares = priors / priors.sum()
        shares = shares / shares.sum()
        # Soft cap elite target hogs; proven WR1s get a slightly higher ceiling.
        career_tgt = recv.get("career_targets_pg", recv["targets_pg"]).fillna(recv["targets_pg"])
        share_cap = np.where(
            recv["position"].eq("WR") & career_tgt.fillna(0).ge(6.5) & recv["hist_games"].fillna(0).ge(16),
            0.32,
            0.30,
        )
        shares = np.minimum(shares, share_cap)
        shares = shares / shares.sum()
        team_tgt = float(players.loc[idx, "team_targets"].iloc[0])
        players.loc[recv.index, "targets_share"] = shares
        players.loc[recv.index, "targets"] = shares * team_tgt

    # Rush attempts: dual-threat QBs keep real designed-rush volume; pocket QBs stay low.
    players["rush_attempts_share"] = 0.0
    players["rush_attempts"] = 0.0
    for team, idx in players.groupby("team").groups.items():
        group = players.loc[idx]
        team_rush = float(group["team_rush_att"].iloc[0])
        qbs = group[group["position"] == "QB"]
        qb_rush = 0.0
        if not qbs.empty:
            score_col = "qb_starter_score" if "qb_starter_score" in qbs.columns else "pass_att_prior"
            starter = qbs.sort_values(score_col, ascending=False).index[0]
            rpg = float(players.at[starter, "rush_att_pg"] if pd.notna(players.at[starter, "rush_att_pg"]) else 0.0)
            games = float(players.at[starter, "games"] if pd.notna(players.at[starter, "games"]) else DEFAULT_GAMES)
            qb_rush = project_qb_rush_attempts(rpg, games)
            players.at[starter, "rush_attempts"] = qb_rush
            players.at[starter, "rush_attempts_share"] = qb_rush / max(team_rush, 1)
            players.at[starter, "is_dual_threat"] = rpg >= 5.0

        remaining = max(team_rush - qb_rush, 0)
        backs = group[group["position"] != "QB"]
        if backs.empty or remaining <= 0:
            continue
        priors = backs["rush_att_prior"].fillna(0)
        # Ensure RBs dominate remaining rush pool.
        pos_boost = backs["position"].map({"RB": 3.0, "WR": 0.15, "TE": 0.05}).fillna(0.1)
        weights = np.maximum(priors, 0) * pos_boost
        if weights.sum() <= 0:
            weights = pos_boost
        shares = weights / weights.sum()
        # Workhorse RBs can hold a larger rush share; committee backs capped lower.
        career_rush = backs.get("career_rush_att_pg", backs["rush_att_pg"]).fillna(backs["rush_att_pg"])
        rush_cap = np.where(
            backs["position"].eq("RB") & career_rush.fillna(0).ge(11.0),
            0.58,
            0.48,
        )
        shares = np.minimum(shares, rush_cap)
        shares = shares / shares.sum()
        players.loc[backs.index, "rush_attempts"] = shares * remaining
        players.loc[backs.index, "rush_attempts_share"] = players.loc[backs.index, "rush_attempts"] / max(team_rush, 1)

    if "is_dual_threat" not in players.columns:
        players["is_dual_threat"] = False
    players["is_dual_threat"] = players["is_dual_threat"].fillna(False)

    players["targets"] = players.get("targets", 0).fillna(0)
    players["pass_attempts"] = players.get("pass_attempts", 0).fillna(0)
    players["rush_attempts"] = players.get("rush_attempts", 0).fillna(0)
    players["pass_attempts_share"] = players.get("pass_attempts_share", 0).fillna(0)
    return players


def project_qb_rush_attempts(rush_att_pg: float, games: float) -> float:
    """
    Map historical QB rush rate into season attempts without flattening everyone to one cap.

    Dual-threat QBs (Allen/Hurts/Lamar/Daniels/Maye types) keep a high floor because
    rushing drives both ceiling and floor in fantasy scoring.
    """
    rpg = max(float(rush_att_pg or 0.0), 0.0)
    g = max(float(games or DEFAULT_GAMES), 1.0)
    raw = rpg * g
    # Scale season floors/ceilings with projected games so partial seasons don't inflate.
    scale = g / float(DEFAULT_GAMES)
    if rpg >= 7.0:  # elite designed runner
        return float(np.clip(raw, 120 * scale, 180 * scale))
    if rpg >= 5.5:  # strong dual-threat
        return float(np.clip(raw, 100 * scale, 165 * scale))
    if rpg >= 4.5:  # quality scrambler / goal-line threat
        return float(np.clip(raw, 80 * scale, 145 * scale))
    if rpg >= 3.0:  # occasional runner
        return float(np.clip(raw, 40 * scale, 95 * scale))
    return float(np.clip(raw, 15 * scale, 60 * scale))  # pocket passer


def project_efficiency_stats(players: pd.DataFrame) -> pd.DataFrame:
    out = players.copy()

    out["ypa"] = out["ypa_shrunk"].fillna(out.get("ypa")).fillna(6.8).clip(4.5, 9.5)
    out["ypc"] = out["ypc_shrunk"].fillna(out.get("ypc")).fillna(4.2).clip(1.5, 8.0)
    out["ypt"] = out["ypt_shrunk"].fillna(out.get("ypt")).fillna(7.5).clip(3.0, 14.0)
    out["catch_rate"] = out["catch_rate_shrunk"].fillna(out.get("catch_rate")).fillna(0.65).clip(0.35, 0.90)
    out["pass_td_rate"] = out["pass_td_rate_shrunk"].fillna(out.get("pass_td_rate")).fillna(0.04).clip(0.015, 0.08)
    out["rush_td_rate"] = out["rush_td_rate_shrunk"].fillna(out.get("rush_td_rate")).fillna(0.035).clip(0.0, 0.12)
    out["rec_td_rate"] = out["rec_td_rate_shrunk"].fillna(out.get("rec_td_rate")).fillna(0.05).clip(0.0, 0.12)
    out["int_rate"] = out["int_rate_shrunk"].fillna(out.get("int_rate")).fillna(0.025).clip(0.005, 0.05)

    # Dual-threat QBs: protect rushing floor/ceiling. One down rushing year shouldn't
    # erase designed-run TD equity that drives fantasy QB1 outcomes.
    qb = out["position"].eq("QB")
    dual = qb & (
        out.get("is_dual_threat", False)
        | out["rush_attempts"].fillna(0).ge(95)
        | out["rush_att_pg"].fillna(0).ge(5.0)
    )
    out.loc[dual, "ypc"] = np.maximum(out.loc[dual, "ypc"], 4.6).clip(upper=7.2)
    # Blend observed rush TD rate toward a dual-threat prior (~6.5% ≈ 8-11 rush TDs).
    dual_td_prior = 0.065
    observed = out.loc[dual, "rush_td_rate"].fillna(dual_td_prior)
    out.loc[dual, "rush_td_rate"] = (0.50 * observed + 0.50 * dual_td_prior).clip(0.045, 0.10)

    # Pocket QBs with inflated scramble YPC on low volume: keep attempts low already;
    # soft-cap unrealistic rush TD rates.
    pocket = qb & ~dual
    out.loc[pocket, "rush_td_rate"] = out.loc[pocket, "rush_td_rate"].clip(upper=0.05)
    out.loc[pocket, "ypc"] = out.loc[pocket, "ypc"].clip(upper=5.5)

    # Year-2/3 ascending QBs: modest pass-efficiency progression on rising volume.
    years = out.get("years_exp", pd.Series(np.nan, index=out.index)).fillna(99)
    hist = out.get("hist_games", pd.Series(0, index=out.index)).fillna(0)
    pass_pg = out.get("pass_att_pg", out["pass_attempts"] / out["games"].clip(lower=1)).fillna(0)
    ascending = qb & years.between(1, 3) & hist.between(8, 34) & pass_pg.ge(26)
    out.loc[ascending, "pass_td_rate"] = (out.loc[ascending, "pass_td_rate"] * 1.08 + 0.002).clip(upper=0.075)
    out.loc[ascending, "ypa"] = (out.loc[ascending, "ypa"] * 1.03).clip(upper=9.5)

    out["pass_yards"] = out["pass_attempts"] * out["ypa"]
    out["pass_tds"] = out["pass_attempts"] * out["pass_td_rate"]
    out["interceptions"] = out["pass_attempts"] * out["int_rate"]
    out["rush_yards"] = out["rush_attempts"] * out["ypc"]
    out["rush_tds"] = out["rush_attempts"] * out["rush_td_rate"]
    out["receptions"] = out["targets"] * out["catch_rate"]
    out["rec_yards"] = out["targets"] * out["ypt"]
    out["rec_tds"] = out["targets"] * out["rec_td_rate"]
    out["fumbles_lost"] = (out["rush_attempts"] + out["targets"]) * 0.005

    g = out["games"].clip(lower=1)
    for col in [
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
    ]:
        out[f"{col}_pg"] = out[col] / g

    out["season"] = 2026
    return out


def reconcile_team_volumes(players: pd.DataFrame, team_features: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    out = players.copy()
    teams = team_features.set_index("team")

    for team, group in out.groupby("team"):
        if team not in teams.index:
            continue
        idx = group.index
        expected_pass = teams.loc[team, "pass_att_per_game"] * DEFAULT_GAMES
        expected_rush = teams.loc[team, "rush_att_per_game"] * DEFAULT_GAMES
        expected_tgt = teams.loc[team, "targets_per_game"] * DEFAULT_GAMES

        qb = group["position"].eq("QB")
        actual_pass = group.loc[qb, "pass_attempts"].sum()
        if actual_pass > 0 and expected_pass > 0:
            scale = expected_pass / actual_pass
            for col in ["pass_attempts", "pass_yards", "pass_tds", "interceptions"]:
                out.loc[idx[qb], col] = out.loc[idx[qb], col] * scale

        qb_rush = group.loc[qb, "rush_attempts"].sum()
        non_qb = ~qb
        remaining_rush = max(expected_rush - qb_rush, 0)
        actual_rush = group.loc[non_qb, "rush_attempts"].sum()
        if actual_rush > 0 and remaining_rush > 0:
            scale = remaining_rush / actual_rush
            for col in ["rush_attempts", "rush_yards", "rush_tds"]:
                out.loc[idx[non_qb], col] = out.loc[idx[non_qb], col] * scale

        actual_tgt = group.loc[non_qb, "targets"].sum()
        if actual_tgt > 0 and expected_tgt > 0:
            scale = expected_tgt / actual_tgt
            for col in ["targets", "receptions", "rec_yards", "rec_tds"]:
                out.loc[idx[non_qb], col] = out.loc[idx[non_qb], col] * scale
            denom = out.loc[idx[non_qb], "targets"].sum()
            if denom > 0:
                out.loc[idx[non_qb], "targets_share"] = out.loc[idx[non_qb], "targets"] / denom

        top_share = out.loc[idx, "targets_share"].max() if "targets_share" in out.columns else 0
        if top_share > 0.38:
            warnings.append(f"{team}: top target share {top_share:.1%} exceeds soft cap")

    # Non-negative guard before per-game recompute so *_pg stays consistent.
    for col in ["rush_yards", "pass_yards", "rec_yards", "rush_attempts", "pass_attempts", "targets"]:
        if col in out.columns:
            negs = int((out[col] < 0).sum())
            if negs:
                warnings.append(f"Clamped {negs} negative {col} values to 0")
                out[col] = out[col].clip(lower=0)

    g = out["games"].clip(lower=1)
    for col in [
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
    ]:
        if col in out.columns:
            out[f"{col}_pg"] = out[col] / g

    return out, warnings


def validate_projections(players: pd.DataFrame) -> list[str]:
    """Return error-level messages; warnings are surfaced separately in build."""
    structured = validate_projection_frame(players)
    return issue_messages(structured, level="error")


def projection_warnings(players: pd.DataFrame) -> list[str]:
    structured = validate_projection_frame(players)
    return issue_messages(structured, level="warn")


def build_team_projection_table(team_features: pd.DataFrame) -> pd.DataFrame:
    out = team_features.copy()
    out["season"] = 2026
    out["games"] = DEFAULT_GAMES
    out["pass_attempts"] = out["pass_att_per_game"] * DEFAULT_GAMES
    out["rush_attempts"] = out["rush_att_per_game"] * DEFAULT_GAMES
    out["targets"] = out["targets_per_game"] * DEFAULT_GAMES
    out["plays"] = out["plays_per_game"] * DEFAULT_GAMES
    return out


def build_projections(
    player_features: pd.DataFrame,
    team_features: pd.DataFrame,
) -> dict:
    allocated = allocate_opportunity(player_features, team_features)
    projected = project_efficiency_stats(allocated)
    reconciled, warnings = reconcile_team_volumes(projected, team_features)
    warnings = list(warnings) + projection_warnings(reconciled)
    issues = validate_projections(reconciled)

    cols = [
        "player_name",
        "team",
        "position",
        "season",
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
        "pass_attempts_share",
        "rush_attempts_share",
        "targets_share",
        "ypa",
        "ypc",
        "ypt",
        "catch_rate",
        "team_plays_pg",
        "team_pass_rate",
        "confidence",
        "team_confidence",
        "is_rookie",
        "hist_games",
        "years_exp",
        "gsis_id",
    ]
    keep = [c for c in cols if c in reconciled.columns]
    players = reconciled[keep].sort_values(["position", "player_name"]).reset_index(drop=True)

    for col in [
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
    ]:
        if col in players.columns:
            players[col] = players[col].astype(float).round(2)

    return {
        "players": players,
        "teams": build_team_projection_table(team_features),
        "warnings": warnings,
        "issues": issues,
    }