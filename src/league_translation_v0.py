"""
League translation v0: apply precomputed per-90 factors (source_league → target_league).

Used for display only. Factors come from build_league_translation_v0.py
(historical same-player, adjacent-season league moves). No modeling here.
"""

import os

import pandas as pd


FACTORS_PATH = "data/processed/league_translation_factors_v0.csv"
TARGET_LEAGUE_DEFAULT = "eng Premier League"
STAT_KEYS = ("goals_per90", "assists_per90", "shots_per90")

# Confidence gating: minutes + league-pair sample size
CONF_HIGH_MIN_MINUTES = 900
CONF_HIGH_MIN_N = 25
CONF_MED_MIN_MINUTES = 450
CONF_MED_MIN_N = 15


def translation_confidence(
    player_minutes: float | None,
    n_transitions: int,
) -> str:
    """
    High: minutes >= 900 AND n_transitions >= 25
    Medium: minutes >= 450 AND n_transitions >= 15
    Low: otherwise
    """
    mins = player_minutes if player_minutes is not None else 0
    try:
        mins = float(mins)
    except (TypeError, ValueError):
        mins = 0
    if mins >= CONF_HIGH_MIN_MINUTES and n_transitions >= CONF_HIGH_MIN_N:
        return "high"
    if mins >= CONF_MED_MIN_MINUTES and n_transitions >= CONF_MED_MIN_N:
        return "medium"
    return "low"


def get_n_transitions_for_pair(
    factors_df: pd.DataFrame,
    source_league: str,
    target_league: str,
) -> int:
    """Return n_pairs (n transitions) for (source_league, target_league), or 0 if missing."""
    if factors_df is None or factors_df.empty or "n_pairs" not in factors_df.columns:
        return 0
    match = factors_df[
        (factors_df["source_league"] == source_league)
        & (factors_df["target_league"] == target_league)
    ]
    if match.empty:
        return 0
    return int(match.iloc[0]["n_pairs"])
# Columns in master that we coalesce for each stat (for display)
STAT_SOURCE_COLS = {
    "goals_per90": ["Per 90 Minutes_Gls", "shooting_Per 90 Minutes_Gls"],
    "assists_per90": ["Per 90 Minutes_Ast", "shooting_Per 90 Minutes_Ast"],
    "shots_per90": ["Standard_Sh/90", "shooting_Standard_Sh/90"],
}


def _load_factors() -> pd.DataFrame:
    if not os.path.exists(FACTORS_PATH):
        return pd.DataFrame()
    df = pd.read_csv(FACTORS_PATH, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def get_factors_df() -> pd.DataFrame:
    """Load factors CSV for use by UI/QA (e.g. confidence lookup)."""
    return _load_factors()


def get_per90_from_row(row: pd.Series) -> dict[str, float | None]:
    """Extract per-90 stats from a player-season row (coalesce across column candidates)."""
    out = {}
    for stat in STAT_KEYS:
        cols = STAT_SOURCE_COLS.get(stat, [])
        val = None
        for c in cols:
            if c in row.index:
                v = pd.to_numeric(row.get(c), errors="coerce")
                if pd.notna(v):
                    val = float(v)
                    break
        out[stat] = val
    return out


def translate_per90(
    source_league: str,
    per90_dict: dict[str, float | None],
    target_league: str = TARGET_LEAGUE_DEFAULT,
    factors_df: pd.DataFrame | None = None,
) -> dict[str, float | None]:
    """
    Apply league translation factors to per-90 stats.

    source_league: league of the input stats (e.g. current player season).
    per90_dict: e.g. {"goals_per90": 0.3, "assists_per90": 0.1, "shots_per90": 2.0}.
    target_league: league we translate to (e.g. Premier League).
    factors_df: optional pre-loaded factors; if None, loaded from FACTORS_PATH.

    Returns dict of same keys with translated values (or original if no factor / same league).
    """
    if not source_league or not per90_dict:
        return dict(per90_dict) if per90_dict else {}
    if str(source_league).strip() == str(target_league).strip():
        return dict(per90_dict)

    if factors_df is None:
        factors_df = _load_factors()
    if factors_df.empty:
        return dict(per90_dict)

    out = {}
    for stat, value in per90_dict.items():
        if value is None or (isinstance(value, float) and (value != value or value < 0)):
            out[stat] = None
            continue
        match = factors_df[
            (factors_df["source_league"] == source_league)
            & (factors_df["target_league"] == target_league)
            & (factors_df["stat"] == stat)
        ]
        if match.empty:
            out[stat] = value
            continue
        row = match.iloc[0]
        factor = float(row.get("factor_shrunk", row.get("factor", 1.0)))
        out[stat] = round(value * factor, 3)
    return out
