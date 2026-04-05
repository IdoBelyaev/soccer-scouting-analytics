import os

import pandas as pd


INPUT_PATH = "data/processed/player_season_master.csv"
OUTPUT_PATH = "data/processed/player_season_upside_v0.csv"

MIN_MINUTES = 300
MIN_GROUP_SIZE = 20


def position_group(pos_value: object) -> str:
    if pd.isna(pos_value):
        return "Other"
    text = str(pos_value)
    main = text.split(",")[0].strip().upper()
    if main in ["DF", "MF", "FW"]:
        return main
    return "Other"


def season_start_year(season_value: object) -> int | None:
    if pd.isna(season_value):
        return None
    text = str(season_value)
    try:
        return int(text.split("-")[0])
    except (IndexError, ValueError):
        return None


def coalesce_series(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    series = pd.Series(pd.NA, index=df.index)
    for col in cols:
        if col in df.columns:
            series = series.fillna(pd.to_numeric(df[col], errors="coerce"))
    return series


def compute_per90(stat_series: pd.Series, minutes_series: pd.Series) -> pd.Series:
    per90 = stat_series / (minutes_series / 90.0)
    return per90.replace([float("inf"), float("-inf")], pd.NA)


def main() -> None:
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    df["position_group"] = df["Pos"].apply(position_group)
    df["season_start"] = df["season"].apply(season_start_year)

    minutes_cols = [
        "Playing Time_Min",
        "standard_Playing Time_Min",
        "shooting_Playing Time_Min",
        "misc_Playing Time_Min",
        "playing_time_Playing Time_Min",
    ]
    minutes_series = coalesce_series(df, minutes_cols)

    stat_map = {
        "Tackles Won": ["Performance_TklW", "misc_Performance_TklW"],
        "Interceptions": ["Performance_Int", "misc_Performance_Int"],
        "Crosses": ["Performance_Crs", "misc_Performance_Crs"],
        "Shots": ["Standard_Sh", "shooting_Standard_Sh"],
        "Shots on Target": ["Standard_SoT", "shooting_Standard_SoT"],
        "Assists": ["Performance_Ast", "misc_Performance_Ast"],
        "Fouls Committed": ["Performance_Fls", "misc_Performance_Fls"],
    }
    role_stats = {
        "DF": ["Tackles Won", "Interceptions", "Fouls Committed", "Crosses"],
        "MF": ["Tackles Won", "Interceptions", "Crosses", "Shots"],
        "FW": ["Shots", "Shots on Target", "Assists", "Crosses"],
    }

    per90_cols: dict[str, str] = {}
    percentile_cols: dict[str, str] = {}

    for stat_name, cols in stat_map.items():
        stat_series = coalesce_series(df, cols)
        per90_col = f"per90_{stat_name.replace(' ', '_').lower()}"
        pct_col = f"pct_{stat_name.replace(' ', '_').lower()}"
        df[per90_col] = compute_per90(stat_series, minutes_series)
        per90_cols[stat_name] = per90_col
        percentile_cols[stat_name] = pct_col

        valid = (minutes_series >= MIN_MINUTES) & df[per90_col].notna()
        df.loc[valid, pct_col] = (
            df.loc[valid]
            .groupby(["league", "season", "position_group"])[per90_col]
            .rank(pct=True)
            .mul(100)
        )

    def role_percentile_avg(row: pd.Series) -> float | None:
        role = row.get("position_group")
        stat_names = role_stats.get(role, [])
        if not stat_names:
            return None
        values = []
        for stat_name in stat_names:
            pct_col = percentile_cols.get(stat_name)
            if pct_col and pd.notna(row.get(pct_col)):
                values.append(float(row.get(pct_col)))
        if not values:
            return None
        return sum(values) / len(values)

    df["role_percentile_avg"] = df.apply(role_percentile_avg, axis=1)

    df = df.sort_values(["Player", "season_start"])
    df["upside_score"] = pd.NA
    df["upside_band"] = "N/A"

    for player, group in df.groupby("Player", sort=False):
        group = group.sort_values("season_start")
        idx = group.index.tolist()
        if len(idx) == 1:
            i = idx[0]
            avg = df.at[i, "role_percentile_avg"]
            age = df.at[i, "Age"]
            if pd.isna(avg):
                df.at[i, "upside_band"] = "N/A"
                df.at[i, "upside_score"] = pd.NA
                continue
            age_value = pd.to_numeric(age, errors="coerce")
            if pd.notna(age_value) and age_value <= 23 and avg >= 60:
                df.at[i, "upside_band"] = "Emerging Upside"
                df.at[i, "upside_score"] = min(max(avg / 100.0, 0.0), 1.0)
            else:
                df.at[i, "upside_band"] = "Limited Upside"
                df.at[i, "upside_score"] = min(max((avg / 100.0) * 0.5, 0.0), 1.0)
            continue

        for j, i in enumerate(idx):
            if j == 0:
                df.at[i, "upside_band"] = "N/A"
                df.at[i, "upside_score"] = pd.NA
                continue
            current_avg = df.at[i, "role_percentile_avg"]
            prev_avg = df.at[idx[j - 1], "role_percentile_avg"]
            if pd.isna(current_avg) or pd.isna(prev_avg):
                df.at[i, "upside_band"] = "N/A"
                df.at[i, "upside_score"] = pd.NA
                continue
            delta = current_avg - prev_avg
            score = min(max((delta + 20.0) / 40.0, 0.0), 1.0)
            if current_avg >= 80 and prev_avg >= 80:
                score = max(score, 0.6)
            if delta >= 0 or (current_avg >= 80 and prev_avg >= 80):
                df.at[i, "upside_band"] = "High Upside"
            else:
                df.at[i, "upside_band"] = "Limited Upside"
            df.at[i, "upside_score"] = score

    out_cols = [
        "Player",
        "Squad",
        "league",
        "season",
        "Pos",
        "Age",
        "Playing Time_Min",
        "position_group",
        "role_percentile_avg",
        "upside_score",
        "upside_band",
    ]
    out = df[out_cols].copy()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved Upside v0 to {OUTPUT_PATH}")
    print(out["upside_band"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
