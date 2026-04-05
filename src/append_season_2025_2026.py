import os

import pandas as pd


RAW_STANDARD = "data/raw/2025-2026_Big_5_European_Leagues_Stats_(players)___FBref.com.csv"
RAW_PLAYING_TIME = "data/raw/2025-2026_Big_5_European_Leagues_Playing_Time_(players)___FBref.com.csv"
MASTER_PATH = "data/processed/player_season_master.csv"
SEASON = "2025-2026"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    return df


def build_season_master(standard: pd.DataFrame, playing_time: pd.DataFrame) -> pd.DataFrame:
    keys = ["Player", "Squad", "league", "season"]

    standard = standard.copy()
    standard = standard.rename(columns={"Comp": "league"})
    standard["season"] = SEASON
    standard = standard.drop_duplicates(subset=keys)

    required_cols = [
        "Age",
        "Pos",
        "Playing Time_Min",
        "Playing Time_MP",
        "Playing Time_Starts",
    ]
    for col in required_cols:
        if col not in standard.columns:
            standard[col] = pd.NA

    master = standard.drop(columns=[c for c in ["stat_type", "source_file"] if c in standard.columns])

    if not playing_time.empty:
        playing_time = playing_time.copy()
        playing_time = playing_time.rename(columns={"Comp": "league"})
        playing_time["season"] = SEASON
        playing_time = playing_time.drop_duplicates(subset=keys)
        playing_time = playing_time.drop(columns=[c for c in ["stat_type", "source_file"] if c in playing_time.columns])
        cols_to_prefix = [c for c in playing_time.columns if c not in keys]
        playing_time = playing_time.rename(columns={c: f"playing_time_{c}" for c in cols_to_prefix})
        master = master.merge(playing_time, on=keys, how="left")

    return master


def main() -> None:
    if not os.path.exists(MASTER_PATH):
        raise FileNotFoundError(f"Missing master file at {MASTER_PATH}")
    if not os.path.exists(RAW_STANDARD):
        raise FileNotFoundError(f"Missing standard CSV at {RAW_STANDARD}")

    standard = pd.read_csv(RAW_STANDARD)
    standard = normalize_columns(standard)
    standard["stat_type"] = "standard"
    standard["season"] = SEASON

    playing_time = pd.DataFrame()
    if os.path.exists(RAW_PLAYING_TIME):
        playing_time = pd.read_csv(RAW_PLAYING_TIME)
        playing_time = normalize_columns(playing_time)
        playing_time["stat_type"] = "playing_time"
        playing_time["season"] = SEASON

    season_master = build_season_master(standard, playing_time)

    master = pd.read_csv(MASTER_PATH)
    master = master[master["season"] != SEASON].copy()

    all_columns = []
    for col in master.columns:
        if col not in all_columns:
            all_columns.append(col)
    for col in season_master.columns:
        if col not in all_columns:
            all_columns.append(col)

    master = master.reindex(columns=all_columns)
    season_master = season_master.reindex(columns=all_columns)
    combined = pd.concat([master, season_master], ignore_index=True)

    combined.to_csv(MASTER_PATH, index=False)
    print(f"Appended {SEASON} to {MASTER_PATH}")
    print(f"2025-2026 rows: {len(season_master)}")


if __name__ == "__main__":
    main()
