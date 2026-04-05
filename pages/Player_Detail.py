import os
import sys

import pandas as pd
import streamlit as st

# League translation (NHLe-style) from same-player adjacent-season moves
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)
try:
    from src.league_translation_v0 import (
        TARGET_LEAGUE_DEFAULT,
        get_factors_df,
        get_n_transitions_for_pair,
        get_per90_from_row,
        translate_per90,
        translation_confidence,
    )
except ImportError:
    TARGET_LEAGUE_DEFAULT = "eng Premier League"
    get_factors_df = None
    get_n_transitions_for_pair = None
    get_per90_from_row = None
    translate_per90 = None
    translation_confidence = None


DATA_PATH = "data/processed/player_season_master.csv"
READINESS_PATH = "outputs/readiness_scores_all_seasons.csv"
UPSIDE_PATH = "data/processed/player_season_upside_v0.csv"
# Pre-existing Transfermarkt-derived dataset (display-only; no scraping in this project).
# Expected CSV: Player, season (e.g. "2022-2023"), and one value column among:
#   market_value_eur, value_eur, estimated_market_value, market_value (numeric).
# Join is on Player + season; if missing, we show "Not available".
MARKET_VALUE_PATH = "data/processed/market_value_transfermarkt.csv"
VALUE_COLUMN_CANDIDATES = ("market_value_eur", "value_eur", "estimated_market_value", "market_value")


def load_players() -> pd.DataFrame:
    """Load player data; same cleaning as main app so lookups match."""
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    df = pd.read_csv(DATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    # Drop duplicate header rows (same as app.py)
    if "Rk" in df.columns:
        df = df[pd.to_numeric(df["Rk"], errors="coerce").notna()].copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()
    if "Player" not in df.columns:
        return pd.DataFrame()
    df = df[df["Player"].notna() & (df["Player"].astype(str).str.lower() != "nan")].copy()
    raw_age = df.get("Age")
    if raw_age is not None:
        age_str = raw_age.astype(str)
        age_base = age_str.str.split("-", n=1).str[0]
        df["Age_num"] = pd.to_numeric(age_base, errors="coerce")
    else:
        df["Age_num"] = pd.NA
    if os.path.exists(READINESS_PATH):
        readiness = pd.read_csv(READINESS_PATH)
        if "readiness_score" not in readiness.columns:
            readiness = readiness.rename(columns={"predicted_probability": "readiness_score"})
        df = df.merge(
            readiness[["Player", "Squad", "league", "season", "readiness_score"]],
            on=["Player", "Squad", "league", "season"],
            how="left",
        )
    if os.path.exists(UPSIDE_PATH):
        upside = pd.read_csv(UPSIDE_PATH)
        df = df.merge(
            upside[["Player", "Squad", "league", "season", "upside_score", "upside_band"]],
            on=["Player", "Squad", "league", "season"],
            how="left",
        )
    # Estimated market value (Transfermarkt-derived, pre-existing dataset; join by Player + season only)
    if os.path.exists(MARKET_VALUE_PATH):
        mv = pd.read_csv(MARKET_VALUE_PATH)
        mv.columns = [str(c).strip() for c in mv.columns]
        if "Player" in mv.columns and "season" in mv.columns:
            value_col = next((c for c in VALUE_COLUMN_CANDIDATES if c in mv.columns), None)
            if value_col is None and len(mv.columns) > 2:
                # Use first numeric column that isn't Player/season
                for c in mv.columns:
                    if c not in ("Player", "season") and pd.api.types.is_numeric_dtype(mv[c]):
                        value_col = c
                        break
            if value_col is not None:
                mv = mv[["Player", "season", value_col]].copy()
                mv = mv.rename(columns={value_col: "estimated_market_value"})
                for col in ["Player", "season"]:
                    if mv[col].dtype == object:
                        mv[col] = mv[col].astype(str).str.strip()
                df = df.merge(mv, on=["Player", "season"], how="left", suffixes=("", "_mv"))
    return df


def season_start_year(season_value: object) -> int | None:
    if pd.isna(season_value):
        return None
    text = str(season_value)
    try:
        return int(text.split("-")[0])
    except (IndexError, ValueError):
        return None


def coalesce_stat(row: pd.Series, cols: list[str]) -> object:
    for col in cols:
        if col in row.index:
            val = row.get(col)
            if pd.notna(val):
                return val
    return pd.NA


def format_market_value(val: object) -> str:
    """Format numeric value for display (scouting context only)."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "Not available"
    num = pd.to_numeric(val, errors="coerce")
    if pd.isna(num) or num < 0:
        return "Not available"
    if num >= 1_000_000:
        return f"€{num / 1_000_000:.1f}m"
    if num >= 1_000:
        return f"€{num / 1_000:.1f}k"
    return f"€{int(num)}"


st.set_page_config(page_title="Player Detail", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; color: #f0f2f6; }
    header, footer { visibility: hidden; }
    section[data-testid="stSidebar"] { display: none; }
    .title { font-size: 36px; font-weight: 700; margin-bottom: 10px; }
    .subtitle { color: #9aa4b2; margin-bottom: 25px; }
    </style>
    """,
    unsafe_allow_html=True,
)

players = load_players()
if players.empty:
    st.markdown("Missing data. Please load `data/processed/player_season_master.csv`.")
    st.stop()

# st.query_params returns string values (or None); old API returned lists
player = st.query_params.get("player")
squad = st.query_params.get("squad")
league = st.query_params.get("league")
season = st.query_params.get("season")

if not player or not squad or not league or not season:
    st.markdown('<div class="title">Player Detail</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Select a player from **Player Season Explorer** (main app), then use **View full detail**.</div>', unsafe_allow_html=True)
    st.stop()

detail = players[
    (players["Player"] == player)
    & (players["Squad"] == squad)
    & (players["league"] == league)
    & (players["season"] == season)
]

if detail.empty:
    st.markdown('<div class="title">Player Detail</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Player not found in current dataset.</div>', unsafe_allow_html=True)
    st.stop()

row = detail.iloc[0]
readiness = row.get("readiness_score")
upside = row.get("upside_score")
if pd.notna(readiness) and pd.notna(upside):
    role_fit = (float(readiness) + float(upside)) / 2
elif pd.notna(readiness):
    role_fit = float(readiness)
else:
    role_fit = pd.NA

st.markdown('<div class="title">Player Detail</div>', unsafe_allow_html=True)
st.markdown(
    f"**{row['Player']}** — {row['Age_num']} | {row['Pos']} | {row['Squad']} | {row['league']}"
)
st.markdown("Role Fit: " + (f"{role_fit:.2f}" if pd.notna(role_fit) else "N/A"))
st.markdown("Readiness: " + (f"{readiness:.2f}" if pd.notna(readiness) else "N/A"))
st.markdown("Upside: " + (f"{upside:.2f}" if pd.notna(upside) else "N/A"))

market_val = row.get("estimated_market_value")
st.markdown(
    "**Estimated Market Value (public estimate):** " + format_market_value(market_val)
)

# League translation (NHLe-style): expected per-90 in target league from historical transitions
if get_per90_from_row and translate_per90 and get_factors_df and get_n_transitions_for_pair and translation_confidence:
    player_league = row.get("league")
    per90 = get_per90_from_row(row)
    factors_df = get_factors_df()
    translated = translate_per90(str(player_league or ""), per90, TARGET_LEAGUE_DEFAULT, factors_df=factors_df)
    target_label = "Premier League" if "Premier" in TARGET_LEAGUE_DEFAULT else TARGET_LEAGUE_DEFAULT
    minutes_val = row.get("minutes")
    if pd.isna(minutes_val) or minutes_val is None:
        minutes_val = coalesce_stat(row, ["Playing Time_Min", "playing_time_Playing Time_Min", "standard_Playing Time_Min", "shooting_Playing Time_Min"])
    minutes_val = pd.to_numeric(minutes_val, errors="coerce")
    n_trans = get_n_transitions_for_pair(factors_df, str(player_league or ""), TARGET_LEAGUE_DEFAULT)
    confidence = translation_confidence(float(minutes_val) if pd.notna(minutes_val) else None, n_trans)
    parts = [f"{k.replace('_per90', '/90')} = {v:.2f}" if v is not None else f"{k.replace('_per90', '/90')} = —" for k, v in translated.items()]
    st.markdown(
        "**Translated output to " + target_label + " (estimate, " + confidence + " confidence):** " + ", ".join(parts)
    )
    if confidence == "low":
        st.caption("Low confidence (small minutes / limited transitions).")
    st.caption(
        "Based on historical league transitions (same player, adjacent seasons). "
        "Light controls for minutes and age; no complex modeling."
    )
elif get_per90_from_row and translate_per90:
    # Fallback if confidence helpers unavailable
    player_league = row.get("league")
    per90 = get_per90_from_row(row)
    translated = translate_per90(str(player_league or ""), per90, TARGET_LEAGUE_DEFAULT)
    target_label = "Premier League" if "Premier" in TARGET_LEAGUE_DEFAULT else TARGET_LEAGUE_DEFAULT
    parts = [f"{k.replace('_per90', '/90')} = {v:.2f}" if v is not None else f"{k.replace('_per90', '/90')} = —" for k, v in translated.items()]
    st.markdown(
        "**Translated output to " + target_label + " (estimate):** " + ", ".join(parts)
    )
    st.caption(
        "Based on historical league transitions (same player, adjacent seasons). "
        "Light controls for minutes and age; no complex modeling."
    )

history = players[players["Player"] == row["Player"]].copy()
history["season_start"] = history["season"].apply(season_start_year)
history = history.sort_values("season_start", ascending=False)

st.markdown("**Past seasons**")
bullet_lines = []
for _, h in history.iterrows():
    minutes = coalesce_stat(
        h,
        [
            "Playing Time_Min",
            "playing_time_Playing Time_Min",
            "standard_Playing Time_Min",
            "misc_Playing Time_Min",
            "shooting_Playing Time_Min",
        ],
    )
    goals = coalesce_stat(
        h,
        ["Standard_Gls", "Performance_Gls", "shooting_Standard_Gls", "misc_Standard_Gls"],
    )
    assists = coalesce_stat(
        h,
        ["Performance_Ast", "misc_Performance_Ast", "shooting_Performance_Ast"],
    )
    minutes_text = f"{int(minutes)}" if pd.notna(minutes) else "N/A"
    goals_text = f"{int(goals)}" if pd.notna(goals) else "N/A"
    assists_text = f"{int(assists)}" if pd.notna(assists) else "N/A"
    bullet_lines.append(
        f"- {h.get('season')} | {h.get('Squad')} | {h.get('league')} | Min: {minutes_text} | G: {goals_text} | A: {assists_text}"
    )
st.markdown("\n".join(bullet_lines))
