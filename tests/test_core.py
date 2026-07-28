"""Unit tests for scoring, scenarios, and NL parser."""

from __future__ import annotations

import pandas as pd
import pytest

from src.nlp import parse_command
from src.scenarios import Adjustment, Scenario, apply_scenario
from src.scoring import add_vbd, get_preset, score_players


def _sample_players() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "player_name": "Joe Burrow",
                "team": "CIN",
                "position": "QB",
                "games": 17,
                "pass_attempts": 550,
                "pass_yards": 4200,
                "pass_tds": 30,
                "interceptions": 10,
                "rush_attempts": 40,
                "rush_yards": 150,
                "rush_tds": 2,
                "targets": 0,
                "receptions": 0,
                "rec_yards": 0,
                "rec_tds": 0,
                "fumbles_lost": 2,
                "pass_attempts_pg": 550 / 17,
                "pass_yards_pg": 4200 / 17,
                "pass_tds_pg": 30 / 17,
                "interceptions_pg": 10 / 17,
                "rush_attempts_pg": 40 / 17,
                "rush_yards_pg": 150 / 17,
                "rush_tds_pg": 2 / 17,
                "targets_pg": 0,
                "receptions_pg": 0,
                "rec_yards_pg": 0,
                "rec_tds_pg": 0,
                "fumbles_lost_pg": 2 / 17,
                "targets_share": 0.0,
                "rush_attempts_share": 0.05,
                "pass_attempts_share": 1.0,
                "team_pass_rate": 0.62,
                "team_plays_pg": 64,
                "ypa": 7.6,
                "ypc": 3.75,
                "ypt": 0,
                "catch_rate": 0,
                "is_rookie": False,
            },
            {
                "player_name": "Ja'Marr Chase",
                "team": "CIN",
                "position": "WR",
                "games": 17,
                "pass_attempts": 0,
                "pass_yards": 0,
                "pass_tds": 0,
                "interceptions": 0,
                "rush_attempts": 5,
                "rush_yards": 20,
                "rush_tds": 0,
                "targets": 160,
                "receptions": 110,
                "rec_yards": 1450,
                "rec_tds": 12,
                "fumbles_lost": 1,
                "pass_attempts_pg": 0,
                "pass_yards_pg": 0,
                "pass_tds_pg": 0,
                "interceptions_pg": 0,
                "rush_attempts_pg": 5 / 17,
                "rush_yards_pg": 20 / 17,
                "rush_tds_pg": 0,
                "targets_pg": 160 / 17,
                "receptions_pg": 110 / 17,
                "rec_yards_pg": 1450 / 17,
                "rec_tds_pg": 12 / 17,
                "fumbles_lost_pg": 1 / 17,
                "targets_share": 0.30,
                "rush_attempts_share": 0.01,
                "pass_attempts_share": 0.0,
                "team_pass_rate": 0.62,
                "team_plays_pg": 64,
                "ypa": 0,
                "ypc": 4.0,
                "ypt": 9.06,
                "catch_rate": 0.6875,
                "is_rookie": False,
            },
            {
                "player_name": "Tee Higgins",
                "team": "CIN",
                "position": "WR",
                "games": 17,
                "pass_attempts": 0,
                "pass_yards": 0,
                "pass_tds": 0,
                "interceptions": 0,
                "rush_attempts": 0,
                "rush_yards": 0,
                "rush_tds": 0,
                "targets": 120,
                "receptions": 75,
                "rec_yards": 1050,
                "rec_tds": 8,
                "fumbles_lost": 0,
                "pass_attempts_pg": 0,
                "pass_yards_pg": 0,
                "pass_tds_pg": 0,
                "interceptions_pg": 0,
                "rush_attempts_pg": 0,
                "rush_yards_pg": 0,
                "rush_tds_pg": 0,
                "targets_pg": 120 / 17,
                "receptions_pg": 75 / 17,
                "rec_yards_pg": 1050 / 17,
                "rec_tds_pg": 8 / 17,
                "fumbles_lost_pg": 0,
                "targets_share": 0.22,
                "rush_attempts_share": 0.0,
                "pass_attempts_share": 0.0,
                "team_pass_rate": 0.62,
                "team_plays_pg": 64,
                "ypa": 0,
                "ypc": 0,
                "ypt": 8.75,
                "catch_rate": 0.625,
                "is_rookie": False,
            },
            {
                "player_name": "Drake London",
                "team": "ATL",
                "position": "WR",
                "games": 17,
                "pass_attempts": 0,
                "pass_yards": 0,
                "pass_tds": 0,
                "interceptions": 0,
                "rush_attempts": 0,
                "rush_yards": 0,
                "rush_tds": 0,
                "targets": 140,
                "receptions": 95,
                "rec_yards": 1200,
                "rec_tds": 8,
                "fumbles_lost": 0,
                "pass_attempts_pg": 0,
                "pass_yards_pg": 0,
                "pass_tds_pg": 0,
                "interceptions_pg": 0,
                "rush_attempts_pg": 0,
                "rush_yards_pg": 0,
                "rush_tds_pg": 0,
                "targets_pg": 140 / 17,
                "receptions_pg": 95 / 17,
                "rec_yards_pg": 1200 / 17,
                "rec_tds_pg": 8 / 17,
                "fumbles_lost_pg": 0,
                "targets_share": 0.28,
                "rush_attempts_share": 0.0,
                "pass_attempts_share": 0.0,
                "team_pass_rate": 0.58,
                "team_plays_pg": 62,
                "ypa": 0,
                "ypc": 0,
                "ypt": 8.57,
                "catch_rate": 0.68,
                "is_rookie": False,
            },
            {
                "player_name": "Christian McCaffrey",
                "team": "SF",
                "position": "RB",
                "games": 17,
                "pass_attempts": 0,
                "pass_yards": 0,
                "pass_tds": 0,
                "interceptions": 0,
                "rush_attempts": 280,
                "rush_yards": 1200,
                "rush_tds": 10,
                "targets": 80,
                "receptions": 65,
                "rec_yards": 550,
                "rec_tds": 4,
                "fumbles_lost": 1,
                "pass_attempts_pg": 0,
                "pass_yards_pg": 0,
                "pass_tds_pg": 0,
                "interceptions_pg": 0,
                "rush_attempts_pg": 280 / 17,
                "rush_yards_pg": 1200 / 17,
                "rush_tds_pg": 10 / 17,
                "targets_pg": 80 / 17,
                "receptions_pg": 65 / 17,
                "rec_yards_pg": 550 / 17,
                "rec_tds_pg": 4 / 17,
                "fumbles_lost_pg": 1 / 17,
                "targets_share": 0.18,
                "rush_attempts_share": 0.55,
                "pass_attempts_share": 0.0,
                "team_pass_rate": 0.55,
                "team_plays_pg": 63,
                "ypa": 0,
                "ypc": 4.29,
                "ypt": 6.875,
                "catch_rate": 0.8125,
                "is_rookie": False,
            },
        ]
    )


def test_half_ppr_scoring():
    df = _sample_players()
    scored = score_players(df, get_preset("half_ppr"))
    chase = scored.loc[scored["player_name"] == "Ja'Marr Chase"].iloc[0]
    # 110*0.5 + 1450*0.1 + 12*6 + 20*0.1 + 0 - 1*2 = 55 + 145 + 72 + 2 - 2 = 272
    assert chase["fpts"] == pytest.approx(272.0, abs=0.1)


def test_vbd_ranks():
    df = score_players(_sample_players(), get_preset("half_ppr"))
    ranked = add_vbd(df)
    assert "vbd" in ranked.columns
    assert ranked["overall_rank"].min() == 1


def test_smart_tiers_break_on_vbd_cliff():
    from src.scoring import assign_smart_tiers, rank_players

    ranked = rank_players(_sample_players(), preset="half_ppr")
    assert "pos_tier" in ranked.columns
    assert "tier" in ranked.columns
    # Within a position, tiers should be non-decreasing as VBD falls.
    for pos, g in ranked.groupby("position"):
        g = g.sort_values("vbd", ascending=False)
        assert list(g["pos_tier"]) == sorted(g["pos_tier"])

    # Artificial cliff: force a huge VBD gap inside WR.
    fake = ranked.copy()
    wrs = fake[fake["position"] == "WR"].sort_values("vbd", ascending=False)
    if len(wrs) >= 2:
        fake.loc[wrs.index[0], "vbd"] = 100.0
        fake.loc[wrs.index[1], "vbd"] = 40.0
        tiered = assign_smart_tiers(fake)
        assert (
            tiered.loc[wrs.index[0], "pos_tier"]
            < tiered.loc[wrs.index[1], "pos_tier"]
        )

def test_pass_volume_scenario_increases_wr_targets():
    df = _sample_players()
    scenario = Scenario(
        adjustments=[Adjustment("team_volume", "CIN", "pass_volume", "pct", 5.0)]
    )
    out = apply_scenario(df, scenario)
    before = df.loc[df["player_name"] == "Ja'Marr Chase", "targets"].iloc[0]
    after = out.loc[out["player_name"] == "Ja'Marr Chase", "targets"].iloc[0]
    assert after == pytest.approx(before * 1.05, rel=1e-3)


def test_games_proration():
    df = _sample_players()
    scenario = Scenario(
        adjustments=[Adjustment("player_games", "Christian McCaffrey", "games", "set", 13)]
    )
    out = apply_scenario(df, scenario)
    row = out.loc[out["player_name"] == "Christian McCaffrey"].iloc[0]
    assert row["games"] == 13
    assert row["rush_yards"] == pytest.approx((1200 / 17) * 13, rel=1e-3)


def test_nl_pass_volume():
    df = _sample_players()
    result = parse_command("Increase Bengals passing volume by 5%", df)
    assert result.ok
    assert len(result.adjustments) == 1
    assert result.adjustments[0].target == "CIN"
    assert result.adjustments[0].value == 5.0


def test_nl_player_games_alias():
    df = _sample_players()
    result = parse_command("Assume CMC plays 13 games", df)
    assert result.ok
    assert result.adjustments[0].target == "Christian McCaffrey"
    assert result.adjustments[0].value == 13


def test_nl_target_bump():
    df = _sample_players()
    result = parse_command("Give Drake London a 3% target share bump", df)
    assert result.ok
    assert result.adjustments[0].target == "Drake London"
    assert result.adjustments[0].mode == "add"
    assert result.adjustments[0].value == pytest.approx(0.03)


def test_validation_catches_negative_and_share_warn():
    from src.validation import issue_messages, validate_projections

    bad = _sample_players().copy()
    bad.loc[bad["player_name"] == "Ja'Marr Chase", "rec_yards"] = -10
    errors = issue_messages(validate_projections(bad), level="error")
    assert any("Negative values" in e for e in errors)

    warn_df = _sample_players().copy()
    warn_df.loc[warn_df["player_name"] == "Ja'Marr Chase", "targets_share"] = 0.55
    warns = issue_messages(validate_projections(warn_df), level="warn")
    assert any("target share" in w.lower() for w in warns)