import os
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st


DATA_PATH = "data/processed/player_season_master.csv"


def load_data() -> pd.DataFrame:
    """Load and clean CSV. No cache so data is always fresh after CSV or code changes."""
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    df = pd.read_csv(DATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    # Drop duplicate header rows (CSV has repeated header lines that would misalign columns)
    if "Rk" in df.columns:
        df = df[pd.to_numeric(df["Rk"], errors="coerce").notna()].copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()
    return df


st.set_page_config(page_title="Player Season Explorer", layout="wide")
st.title("Player Season Explorer")

df = load_data()
if df.empty:
    st.warning("Missing data: load `data/processed/player_season_master.csv`.")
    st.stop()

# Filters
col_season, col_league, col_squad, col_pos = st.columns(4)

def _clean_options(ser: pd.Series) -> list:
    """Unique non-empty values, excluding nan string and blank."""
    vals = ser.astype(str).str.strip().replace("", pd.NA).replace("nan", pd.NA).dropna().unique()
    return sorted(v for v in vals if str(v).strip() and str(v).lower() != "nan")

seasons = ["All"] + _clean_options(df["season"])
leagues = ["All"] + _clean_options(df["league"])
squads = ["All"] + _clean_options(df["Squad"])

# Position: use Pos (always populated); standard_Pos is often empty in this CSV
pos_col = "Pos"
_pos_std = _clean_options(df["standard_Pos"]) if "standard_Pos" in df.columns else []
_pos_main = _clean_options(df["Pos"])
positions = ["All"] + sorted(set(_pos_main) | set(_pos_std))

with col_season:
    season_filter = st.selectbox("Season", seasons)
with col_league:
    league_filter = st.selectbox("League", leagues)
with col_squad:
    squad_filter = st.selectbox("Squad", squads)
with col_pos:
    position_filter = st.selectbox("Position", positions)

min_col = "standard_Playing Time_Min" if "standard_Playing Time_Min" in df.columns else "Playing Time_Min"
if min_col in df.columns:
    min_vals = pd.to_numeric(df[min_col], errors="coerce").dropna()
    if len(min_vals) > 0 and pd.notna(min_vals.min()) and pd.notna(min_vals.max()):
        min_min, max_min = int(min_vals.min()), int(min_vals.max())
        minutes_range = st.slider("Minutes range", min_value=min_min, max_value=max_min, value=(min_min, max_min))
    else:
        minutes_range = st.slider("Minutes range", min_value=0, max_value=9999, value=(0, 9999))
else:
    minutes_range = (0, 9999)

player_search = st.text_input("Player search", placeholder="Search by name (case-insensitive)")
player_search = (player_search or "").strip()

# Resolve player column (in case of BOM or whitespace in CSV header)
player_col = next((c for c in df.columns if c.strip().rstrip("\ufeff") == "Player"), "Player")

# Apply filters
filtered = df.copy()
if season_filter != "All":
    filtered = filtered[filtered["season"].astype(str) == season_filter]
if league_filter != "All":
    filtered = filtered[filtered["league"].astype(str) == league_filter]
if squad_filter != "All":
    filtered = filtered[filtered["Squad"].astype(str) == squad_filter]
if position_filter != "All":
    # Match single position (e.g. MF) or combined (e.g. "MF,FW" contains "MF")
    filtered = filtered[
        filtered[pos_col].astype(str).str.contains(position_filter, regex=False, na=False)
    ]
if min_col in filtered.columns:
    mins = pd.to_numeric(filtered[min_col], errors="coerce")
    # Keep rows where minutes is in range OR missing (don't drop rows with no minutes data)
    filtered = filtered[
        mins.isna() | ((mins >= minutes_range[0]) & (mins <= minutes_range[1]))
    ]
if player_search and player_col in filtered.columns:
    filtered = filtered[
        filtered[player_col].astype(str).str.contains(player_search, case=False, na=False, regex=False)
    ]

# Results table
st.subheader("Results")
st.caption(f"{len(filtered)} rows")
if filtered.empty:
    st.info(
        "No rows match the current filters. Try setting **Season**, **League**, or **Squad** to **All** to see what data is available. "
        "If you still see no data or missing Position options, use the app menu (⋮) → **Clear cache** and refresh."
    )
else:
    st.dataframe(filtered, use_container_width=True)

# Player summary: select a row
st.subheader("Player summary")
if filtered.empty:
    st.write("Select filters to see results and choose a player.")
else:
    options = filtered.apply(
        lambda r: f"{r.get(player_col, '')} | {r.get('Squad', '')} | {r.get('league', '')} | {r.get('season', '')}",
        axis=1,
    ).tolist()
    choice = st.selectbox("Select a row", range(len(filtered)), format_func=lambda i: options[i])
    row = filtered.iloc[choice]

    summary_specs = [
        ("Player", player_col),
        ("Squad", "Squad"),
        ("league", "league"),
        ("season", "season"),
        ("standard_Pos", "standard_Pos"),
        ("standard_Age", "standard_Age"),
        ("standard_Playing Time_Min", "standard_Playing Time_Min"),
        ("standard_Standard_Gls", "standard_Standard_Gls"),
        ("standard_Performance_Ast", "standard_Performance_Ast"),
    ]
    fallbacks = {
        "standard_Standard_Gls": "Standard_Gls",
        "standard_Performance_Ast": "Performance_Ast",
        "standard_Pos": "Pos",
        "standard_Age": "Age",
        "standard_Playing Time_Min": "Playing Time_Min",
    }
    for label, col in summary_specs:
        use_col = col if col in row.index else fallbacks.get(col)
        if use_col and use_col in row.index:
            val = row[use_col]
            st.write(f"**{label}:** {val}")

    st.markdown("---")
    q = lambda v: quote_plus(str(v or ""))
    detail_url = f"Player_Detail?player={q(row.get(player_col))}&squad={q(row.get('Squad'))}&league={q(row.get('league'))}&season={q(row.get('season'))}"
    st.link_button("View full detail →", detail_url)
