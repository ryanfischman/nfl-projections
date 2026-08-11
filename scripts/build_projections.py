#!/usr/bin/env python3
"""Build 2026 projections from nflverse data."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_features
from src.ingest import ingest_all
from src.models import build_projections
from src.paths import DATA_PROCESSED, META_PATH, PROJECTIONS_PATH, SCENARIOS_DIR, TEAM_PROJECTIONS_PATH
from src.scenarios import load_scenario, apply_scenario
from src.scoring import rank_players


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 2026 NFL fantasy projections")
    parser.add_argument("--force", action="store_true", help="Refetch nflverse data even if cached")
    parser.add_argument(
        "--scenario",
        default="news_july_2026",
        help="Optional scenario YAML name in scenarios/ (default: news_july_2026; use '' to skip)",
    )
    args = parser.parse_args()

    print("Ingesting nflverse data...")
    data = ingest_all(force=args.force)

    print("Engineering features...")
    features = build_features(
        player_stats=data["player_stats"],
        rosters=data["rosters"],
        coaching_staff=data["coaching_staff"],
    )

    print("Building projections...")
    result = build_projections(features["player_features"], features["team_features"])
    players = result["players"]
    teams = result["teams"]

    scenario_name = (args.scenario or "").strip()
    applied_scenario = None
    if scenario_name:
        scenario_path = SCENARIOS_DIR / f"{scenario_name}.yaml"
        if not scenario_path.exists():
            print(f"Scenario not found: {scenario_path}", file=sys.stderr)
            return 1
        print(f"Applying scenario: {scenario_path.name}...")
        scenario = load_scenario(scenario_path)
        players = apply_scenario(players, scenario)
        applied_scenario = scenario.name

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    players.to_parquet(PROJECTIONS_PATH, index=False)
    teams.to_parquet(TEAM_PROJECTIONS_PATH, index=False)

    # Also write CSV for easy inspection.
    players.to_csv(DATA_PROCESSED / "projections_2026.csv", index=False)
    teams.to_csv(DATA_PROCESSED / "team_projections_2026.csv", index=False)

    ranked = rank_players(players, preset="half_ppr")
    print("\nTop 15 Half-PPR by VBD:")
    cols = ["overall_rank", "player_name", "team", "position", "fpts", "vbd", "confidence"]
    print(ranked[cols].head(15).to_string(index=False))

    ranked_path = DATA_PROCESSED / "rankings_half_ppr_2026.csv"
    rank_cols = [
        c
        for c in [
            "overall_rank",
            "pos_rank",
            "tier",
            "pos_tier",
            "player_name",
            "team",
            "position",
            "games",
            "fpts",
            "fpts_pg",
            "vbd",
            "pass_yards",
            "pass_tds",
            "rush_attempts",
            "rush_yards",
            "rush_tds",
            "targets",
            "receptions",
            "rec_yards",
            "rec_tds",
            "targets_share",
            "confidence",
        ]
        if c in ranked.columns
    ]
    ranked[rank_cols].to_csv(ranked_path, index=False)

    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "player_count": int(len(players)),
        "team_count": int(len(teams)),
        "scenario": applied_scenario,
        "warnings": result["warnings"],
        "issues": result["issues"],
        "projections_path": str(PROJECTIONS_PATH),
        "rankings_path": str(ranked_path),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    if result["warnings"]:
        print("\nWarnings:")
        for w in result["warnings"][:20]:
            print(f"  - {w}")
    if result["issues"]:
        print("\nIssues:")
        for i in result["issues"]:
            print(f"  - {i}")
        return 1

    print(f"\nWrote {PROJECTIONS_PATH}")
    print(f"Wrote {TEAM_PROJECTIONS_PATH}")
    print(f"Wrote {ranked_path}")
    print(f"Wrote {META_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())