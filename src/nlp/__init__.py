"""Natural-language command parser for scenario adjustments."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.paths import PLAYER_ALIASES_PATH, TEAM_ALIASES
from src.scenarios import Adjustment


@dataclass
class ParseResult:
    ok: bool
    adjustments: list[Adjustment] = field(default_factory=list)
    message: str = ""
    candidates: list[str] = field(default_factory=list)
    raw: str = ""


def load_aliases(path: Path = PLAYER_ALIASES_PATH) -> dict[str, str]:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return {str(k).lower(): str(v) for k, v in (data.get("aliases") or {}).items()}


def resolve_team(token: str) -> tuple[str | None, list[str]]:
    t = token.strip().upper()
    # Ambiguous LA
    if t in {"LA", "LOS ANGELES"}:
        return None, ["LAR", "LAC"]
    if t in TEAM_ALIASES:
        return TEAM_ALIASES[t], []
    # Title-case city/name lookup
    key = token.strip().upper()
    if key in TEAM_ALIASES:
        return TEAM_ALIASES[key], []
    # Partial match on values keys
    matches = sorted({v for k, v in TEAM_ALIASES.items() if key in k or key == v})
    if len(matches) == 1:
        return matches[0], []
    if len(matches) > 1:
        return None, matches
    return None, []


def resolve_player(token: str, players: pd.DataFrame, aliases: dict[str, str] | None = None) -> tuple[str | None, list[str]]:
    aliases = aliases or load_aliases()
    raw = token.strip()
    name = aliases.get(raw.lower(), raw)

    exact = players[players["player_name"].str.lower() == name.lower()]
    if len(exact) == 1:
        return exact.iloc[0]["player_name"], []
    if len(exact) > 1:
        return None, [f"{r.player_name} ({r.team} {r.position})" for r in exact.itertuples()]

    contains = players[players["player_name"].str.lower().str.contains(name.lower(), na=False, regex=False)]
    if len(contains) == 1:
        return contains.iloc[0]["player_name"], []
    if len(contains) > 1:
        # Prefer starts-with
        starts = contains[contains["player_name"].str.lower().str.startswith(name.lower())]
        if len(starts) == 1:
            return starts.iloc[0]["player_name"], []
        return None, [f"{r.player_name} ({r.team} {r.position})" for r in contains.head(8).itertuples()]
    return None, []


_PCT_RE = re.compile(
    r"(?P<verb>increase|decrease|boost|cut|raise|lower|bump|drop)\s+"
    r"(?P<sub>.+?)\s+(?:by\s+)?(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)\s*%",
    re.I,
)
_SET_SHARE_RE = re.compile(
    r"(?:set\s+)?(?P<player>.+?)\s+target\s+share\s+to\s+(?P<num>\d+(?:\.\d+)?)\s*%?",
    re.I,
)
_GAMES_RE = re.compile(
    r"(?:assume|set)?\s*(?P<player>.+?)\s+(?:plays?|to)\s+(?P<num>\d+(?:\.\d+)?)\s*games?",
    re.I,
)
_PASS_VOL_RE = re.compile(
    r"(?P<verb>increase|decrease|boost|cut|raise|lower)\s+"
    r"(?P<team>.+?)\s+pass(?:ing)?\s+volume\s+(?:by\s+)?(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)\s*%",
    re.I,
)
_RUSH_VOL_RE = re.compile(
    r"(?P<verb>increase|decrease|boost|cut|raise|lower)\s+"
    r"(?P<team>.+?)\s+rush(?:ing)?\s+volume\s+(?:by\s+)?(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)\s*%",
    re.I,
)
_TARGET_BUMP_RE = re.compile(
    r"(?:give|bump|boost|increase)\s+(?P<player>.+?)\s+(?:a\s+)?(?:target\s+share\s+)?"
    r"(?P<sign>[+-])?(?P<num>\d+(?:\.\d+)?)\s*%(?:\s+target(?:\s+share)?)?",
    re.I,
)
_ROOKIE_WR_RE = re.compile(
    r"(?:boost|increase)\s+all\s+rookie\s+wr\s+target\s+shares?\s+by\s+(?P<num>\d+(?:\.\d+)?)\s*%",
    re.I,
)


def _signed_pct(verb: str, num: float, sign: str | None = None) -> float:
    neg_verbs = {"decrease", "cut", "lower", "drop"}
    value = float(num)
    if sign == "-":
        return -abs(value)
    if sign == "+":
        return abs(value)
    if verb.lower() in neg_verbs:
        return -abs(value)
    return abs(value)


def parse_command(text: str, players: pd.DataFrame, aliases: dict[str, str] | None = None) -> ParseResult:
    """Parse a natural-language projection tweak into typed Adjustment(s)."""
    aliases = aliases or load_aliases()
    raw = text.strip()
    if not raw:
        return ParseResult(False, message="Empty command", raw=raw)

    # Split simple multi-commands on ' and ' / ';'
    parts = re.split(r"\s+and\s+|;|\n", raw)
    adjustments: list[Adjustment] = []
    messages: list[str] = []

    for part in parts:
        part = part.strip(" .")
        if not part:
            continue

        m = _ROOKIE_WR_RE.search(part)
        if m:
            if "is_rookie" in players.columns:
                rookies = players[players["is_rookie"].fillna(False) & (players["position"] == "WR")]
            elif "years_exp" in players.columns:
                rookies = players[(players["years_exp"].fillna(99) == 0) & (players["position"] == "WR")]
            else:
                rookies = players.iloc[0:0]
            if rookies.empty:
                return ParseResult(False, message="No rookie WRs found in projection set", raw=raw)
            for name in rookies["player_name"]:
                adjustments.append(
                    Adjustment(
                        kind="player_share",
                        target=name,
                        field="target_share",
                        mode="pct",
                        value=float(m.group("num")),
                        notes=part,
                    )
                )
            messages.append(f"Boosted {len(rookies)} rookie WR target shares by {m.group('num')}%")
            continue

        m = _PASS_VOL_RE.search(part)
        if m:
            team, cands = resolve_team(m.group("team"))
            if team is None:
                return ParseResult(False, message=f"Ambiguous/unknown team: {m.group('team')}", candidates=cands, raw=raw)
            value = _signed_pct(m.group("verb"), float(m.group("num")), m.group("sign"))
            adjustments.append(
                Adjustment(kind="team_volume", target=team, field="pass_volume", mode="pct", value=value, notes=part)
            )
            messages.append(f"{team} passing volume {value:+.1f}%")
            continue

        m = _RUSH_VOL_RE.search(part)
        if m:
            team, cands = resolve_team(m.group("team"))
            if team is None:
                return ParseResult(False, message=f"Ambiguous/unknown team: {m.group('team')}", candidates=cands, raw=raw)
            value = _signed_pct(m.group("verb"), float(m.group("num")), m.group("sign"))
            adjustments.append(
                Adjustment(kind="team_volume", target=team, field="rush_volume", mode="pct", value=value, notes=part)
            )
            messages.append(f"{team} rushing volume {value:+.1f}%")
            continue

        m = _SET_SHARE_RE.search(part)
        if m:
            player, cands = resolve_player(m.group("player"), players, aliases)
            if player is None:
                return ParseResult(False, message=f"Player not found/ambiguous: {m.group('player')}", candidates=cands, raw=raw)
            adjustments.append(
                Adjustment(
                    kind="player_share",
                    target=player,
                    field="target_share",
                    mode="set",
                    value=float(m.group("num")) / 100.0,
                    notes=part,
                )
            )
            messages.append(f"Set {player} target share to {m.group('num')}%")
            continue

        m = _GAMES_RE.search(part)
        if m:
            player, cands = resolve_player(m.group("player"), players, aliases)
            if player is None:
                return ParseResult(False, message=f"Player not found/ambiguous: {m.group('player')}", candidates=cands, raw=raw)
            adjustments.append(
                Adjustment(
                    kind="player_games",
                    target=player,
                    field="games",
                    mode="set",
                    value=float(m.group("num")),
                    notes=part,
                )
            )
            messages.append(f"Set {player} games to {m.group('num')}")
            continue

        m = _TARGET_BUMP_RE.search(part)
        if m:
            player, cands = resolve_player(m.group("player"), players, aliases)
            if player is None:
                return ParseResult(False, message=f"Player not found/ambiguous: {m.group('player')}", candidates=cands, raw=raw)
            value = float(m.group("num"))
            if m.group("sign") == "-":
                value = -abs(value)
            adjustments.append(
                Adjustment(
                    kind="player_share",
                    target=player,
                    field="target_share",
                    mode="add",
                    value=value / 100.0,
                    notes=part,
                )
            )
            messages.append(f"{player} target share {value:+.1f} pp")
            continue

        # Generic team pace / pass rate patterns
        m = re.search(
            r"(?P<verb>increase|decrease|boost|cut|raise|lower)\s+(?P<team>.+?)\s+"
            r"(?P<field>pass rate|pace|plays(?:/game)?)\s+(?:by\s+)?(?P<num>\d+(?:\.\d+)?)\s*%",
            part,
            re.I,
        )
        if m:
            team, cands = resolve_team(m.group("team"))
            if team is None:
                return ParseResult(False, message=f"Ambiguous/unknown team: {m.group('team')}", candidates=cands, raw=raw)
            field_raw = m.group("field").lower()
            field = "pass_rate" if "pass" in field_raw else "pace"
            value = _signed_pct(m.group("verb"), float(m.group("num")))
            adjustments.append(
                Adjustment(kind="team_volume", target=team, field=field, mode="pct", value=value, notes=part)
            )
            messages.append(f"{team} {field} {value:+.1f}%")
            continue

        return ParseResult(
            False,
            message=(
                "Could not parse command. Try examples like:\n"
                "- Increase Bengals passing volume by 5%\n"
                "- Set Marvin Harrison Jr. target share to 28%\n"
                "- Assume Christian McCaffrey plays 13 games\n"
                "- Give Drake London a 3% target share bump"
            ),
            raw=raw,
        )

    return ParseResult(True, adjustments=adjustments, message="; ".join(messages), raw=raw)


def format_preview(result: ParseResult) -> str:
    if not result.ok:
        msg = result.message
        if result.candidates:
            msg += "\nCandidates: " + ", ".join(result.candidates)
        return msg
    lines = [result.message or "Parsed OK"]
    for adj in result.adjustments:
        lines.append(f"- {adj.kind}: {adj.target} {adj.field} {adj.mode} {adj.value}")
    return "\n".join(lines)