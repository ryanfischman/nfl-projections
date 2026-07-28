# 2026 NFL Fantasy Projections

Season-long **2026** NFL player/team statistical projections from nflverse historical data and coaching-staff tendencies, plus an interactive Streamlit app for fantasy scoring, VBD rankings, and what-if scenario tweaks (including natural language).

## Quick start

```bash
cd ~/Projects/nfl-projections
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build projections (downloads/caches nflverse data)
python scripts/build_projections.py

# Launch the app
streamlit run src/app/Home.py
```

Re-fetch raw data:

```bash
python scripts/build_projections.py --force
```

## What v1 includes

- **Ingest**: `nflreadpy` player stats, team stats, rosters, schedules, snaps/depth charts when available
- **Features**: weighted multi-season opportunity + efficiency; coaching tendency blend via [`config/coaching_staff_2026.yaml`](config/coaching_staff_2026.yaml)
- **Projections**: team volume → player opportunity shares → efficiency → season totals, with volume reconciliation
- **Scoring**: Standard / Half-PPR / Full PPR / TE Premium + custom weights + VBD
- **Scenario Lab**: team/player tweaks, save/load YAML scenarios, baseline vs adjusted deltas
- **Natural language**: parse commands like:
  - `Increase Bengals passing volume by 5%`
  - `Set Marvin Harrison Jr. target share to 28%`
  - `Assume CMC plays 13 games`
  - `Give Drake London a 3% target share bump`

## Manual config overrides

| File | Purpose |
|------|---------|
| [`config/coaching_staff_2026.yaml`](config/coaching_staff_2026.yaml) | HC/OC map + tendency source team (nflverse has no staff table) |
| [`config/roster_overrides.yaml`](config/roster_overrides.yaml) | FA/trade moves, **depth_chart** starter order, excludes |
| [`config/player_aliases.yaml`](config/player_aliases.yaml) | Nicknames for NL matching |
| [`config/scoring_presets.yaml`](config/scoring_presets.yaml) | Fantasy scoring presets + league defaults |

Depth-chart overrides are the fastest way to fix bad QB starter allocations when nflverse rostermoves or small-sample backups inflate attempt rates. After editing overrides, rebuild:

```bash
python scripts/build_projections.py
```

Example scenarios live in [`scenarios/`](scenarios/) (loadable from Scenario Lab).

## Model assumptions

- History window: **2019–2025**, with **heavy recency** (2025 ≈ 45% of season weight; last 2 seasons blend 65% of opportunity rates)
- **Aging curves** discount opportunity/efficiency/games for veteran RB/WR/TE (milder for QB rushing)
- **Dual-threat QBs** keep a higher rush floor/ceiling (attempts + rush TD prior); pocket passers are not flattened to the same carry total
- Default **17 games**, reduced for older skill players via age_games_factor
- Coaching hires that change scheme can point `tendency_source_team` at a proxy offense
- Rookies / low-sample players are flagged **low confidence** and seeded with positional priors
- K / DST / IDP are out of scope for v1
- Bonus scoring thresholds (40+ yard TDs, etc.) are out of scope without yardage distributions
- Rankings are model-driven, not ADP; use public ADP (FantasyPros, etc.) as an external sanity check

## Project layout

```
config/           # scoring, coaching, roster, aliases
data/raw/         # cached nflverse pulls
data/processed/   # projections parquet/csv + build meta
src/ingest/       # data loading
src/features/     # feature engineering
src/models/       # projection + reconciliation
src/scoring/      # fantasy points + VBD
src/scenarios/    # what-if engine
src/nlp/          # natural-language parser
src/app/          # Streamlit UI
scripts/          # build_projections.py
tests/            # unit tests
```

## Tests

```bash
pytest
```

## Notes

- First build needs network access to download nflverse datasets; later runs use `data/raw/` cache.
- Roster year freshness depends on nflverse publication timing; use roster overrides for late moves.
- Natural language is a **command layer** over typed scenario adjustments — always preview before applying in the UI.
