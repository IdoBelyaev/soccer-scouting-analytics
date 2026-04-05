import os

import pandas as pd


DATA_PATH = "data/processed/player_season_master.csv"
READINESS_PATH = "outputs/readiness_scores_all_seasons.csv"

ELITE_THRESHOLD = 0.65
MIN_MINUTES = 300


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


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    readiness = pd.read_csv(READINESS_PATH)
    if "readiness_score" not in readiness.columns:
        readiness = readiness.rename(columns={"predicted_probability": "readiness_score"})
    df = df.merge(
        readiness,
        on=["Player", "Squad", "league", "season"],
        how="left",
    )
    return df


def main() -> None:
    df = load_data()

    minutes_cols = [
        "Playing Time_Min",
        "standard_Playing Time_Min",
        "shooting_Playing Time_Min",
        "misc_Playing Time_Min",
        "playing_time_Playing Time_Min",
    ]
    minutes = coalesce_series(df, minutes_cols)
    df["minutes_used"] = minutes

    outfield = df["Pos"] != "GK"
    has_readiness = df["readiness_score"].notna()
    enough_minutes = df["minutes_used"] >= MIN_MINUTES

    universe = df[outfield & has_readiness & enough_minutes].copy()

    elite_squads = {
        "eng Premier League": [
            "Manchester City",
            "Arsenal",
            "Liverpool",
            "Manchester Utd",
            "Manchester United",
            "Chelsea",
            "Tottenham",
            "Tottenham Hotspur",
        ],
        "es La Liga": [
            "Real Madrid",
            "Barcelona",
            "Atlético Madrid",
            "Atletico Madrid",
        ],
        "it Serie A": [
            "Inter",
            "Internazionale",
            "AC Milan",
            "Juventus",
            "Napoli",
        ],
        "de Bundesliga": [
            "Bayern Munich",
            "Bayern München",
            "Borussia Dortmund",
            "RB Leipzig",
        ],
        "fr Ligue 1": [
            "Paris Saint-Germain",
            "PSG",
            "Monaco",
        ],
    }

    squad_avg = (
        df.groupby(["league", "season", "Squad"], dropna=False)["readiness_score"]
        .mean()
        .rename("squad_readiness_avg")
        .reset_index()
    )
    universe = universe.merge(
        squad_avg,
        on=["league", "season", "Squad"],
        how="left",
    )

    print("\nSquad readiness distribution in targets universe:")
    print(
        universe["squad_readiness_avg"]
        .describe(percentiles=[0.5, 0.9, 0.95])
        .loc[["min", "50%", "90%", "95%", "max"]]
        .to_string()
    )

    universe["season_start"] = universe["season"].apply(season_start_year)
    universe["prev_season"] = universe["season_start"].apply(
        lambda year: f"{year - 1}-{year}" if pd.notna(year) else pd.NA
    )

    join_keys = ["Player", "league"]

    prev_lookup = df.merge(
        squad_avg,
        on=["league", "season", "Squad"],
        how="left",
    )[
        join_keys + ["season", "readiness_score", "squad_readiness_avg", "Squad"]
    ].copy()
    prev_lookup = prev_lookup.rename(
        columns={
            "season": "prev_season",
            "readiness_score": "prev_readiness_score",
            "squad_readiness_avg": "prev_squad_avg",
            "Squad": "prev_Squad",
        }
    )
    universe = universe.merge(
        prev_lookup,
        on=join_keys + ["prev_season"],
        how="left",
    )

    universe["removed_elite_list"] = universe.apply(
        lambda row: row.get("Squad") in elite_squads.get(str(row.get("league")), []),
        axis=1,
    )
    universe["removed_elite_threshold"] = universe["squad_readiness_avg"] >= ELITE_THRESHOLD
    readiness_delta = universe["readiness_score"] - universe["prev_readiness_score"]
    squad_delta = universe["squad_readiness_avg"] - universe["prev_squad_avg"]
    readiness_threshold = readiness_delta.dropna().quantile(0.90)
    squad_threshold = squad_delta.dropna().quantile(0.90)
    if pd.isna(readiness_threshold):
        readiness_threshold = 0.15
    if pd.isna(squad_threshold):
        squad_threshold = 0.10
    universe["breakout_jump"] = (
        (readiness_delta >= readiness_threshold)
        & (universe["Squad"] == universe["prev_Squad"])
    )
    universe["market_jump"] = (
        (readiness_delta >= readiness_threshold)
        & (squad_delta >= squad_threshold)
        & (universe["Squad"] != universe["prev_Squad"])
    )
    universe["removed_big_jump"] = universe["market_jump"]
    removal_flags = [
        "removed_elite_list",
        "removed_elite_threshold",
        "removed_big_jump",
    ]
    universe["removed_reason_count"] = universe[removal_flags].sum(axis=1)
    universe["removed_multiple_reasons"] = universe["removed_reason_count"] >= 2
    universe["market_feasible"] = universe["removed_reason_count"] == 0

    print("1) Targets universe rows:", len(universe))
    print("\n2) market_feasible counts and rates")
    counts = universe["market_feasible"].value_counts(dropna=False)
    rates = (counts / len(universe)).round(4)
    print(pd.DataFrame({"count": counts, "rate": rates}).to_string())

    print("\n3) Removal reason breakdown")
    breakdown = {
        "removed_elite_list": universe["removed_elite_list"].sum(),
        "removed_elite_threshold": universe["removed_elite_threshold"].sum(),
        "removed_big_jump": universe["removed_big_jump"].sum(),
        "removed_multiple_reasons": universe["removed_multiple_reasons"].sum(),
    }
    for key, value in breakdown.items():
        print(f"{key}: {int(value)}")
    print(f"breakout_jump: {int(universe['breakout_jump'].sum())}")
    print(f"market_jump: {int(universe['market_jump'].sum())}")
    print("\nBig-jump thresholds (90th percentile deltas):")
    print(f"readiness_delta_threshold: {readiness_threshold:.4f}")
    print(f"squad_delta_threshold: {squad_threshold:.4f}")

    print("\n4) Top 10 squads by removed count")
    removed = universe[~universe["market_feasible"]].copy()
    squad_removed = (
        removed.groupby(["league", "season", "Squad"], dropna=False)
        .agg(removed_count=("Player", "count"), squad_avg=("squad_readiness_avg", "mean"))
        .sort_values("removed_count", ascending=False)
        .head(10)
    )
    print(squad_removed.to_string())

    print("\n5) Example players")
    elite_examples = removed[removed["removed_elite_list"]].head(5)[
        ["Player", "Squad", "season", "squad_readiness_avg", "readiness_score"]
    ]
    print("\nElite-removed examples:")
    print(elite_examples.to_string(index=False))

    big_jump_examples = removed[removed["removed_big_jump"]].head(5)[
        [
            "Player",
            "season",
            "Squad",
            "prev_Squad",
            "prev_readiness_score",
            "readiness_score",
            "prev_squad_avg",
            "squad_readiness_avg",
        ]
    ]
    print("\nBig-jump removed examples:")
    print(big_jump_examples.to_string(index=False))

    breakout_examples = universe[universe["breakout_jump"]].head(5)[
        [
            "Player",
            "season",
            "Squad",
            "prev_Squad",
            "prev_readiness_score",
            "readiness_score",
            "prev_squad_avg",
            "squad_readiness_avg",
        ]
    ]
    print("\nBreakout jump examples:")
    print(breakout_examples.to_string(index=False))

    market_examples = universe[universe["market_jump"]].head(5)[
        [
            "Player",
            "season",
            "Squad",
            "prev_Squad",
            "prev_readiness_score",
            "readiness_score",
            "prev_squad_avg",
            "squad_readiness_avg",
        ]
    ]
    print("\nMarket jump examples:")
    print(market_examples.to_string(index=False))

    feasible_examples = universe[universe["market_feasible"]].head(5)[
        ["Player", "Squad", "season", "readiness_score", "squad_readiness_avg"]
    ]
    print("\nFeasible examples:")
    print(feasible_examples.to_string(index=False))

    print("\n6) Prev-season join validation")
    prev_mask = universe["prev_season"].notna()
    prev_readiness_rate = universe.loc[prev_mask, "prev_readiness_score"].notna().mean()
    prev_squad_rate = universe.loc[prev_mask, "prev_squad_avg"].notna().mean()
    print(f"Prev readiness available: {prev_readiness_rate:.2%}")
    print(f"Prev squad avg available: {prev_squad_rate:.2%}")
    prev_possible = universe.merge(
        df[join_keys + ["season"]],
        left_on=join_keys + ["prev_season"],
        right_on=join_keys + ["season"],
        how="left",
        indicator=True,
    )
    prev_exists_mask = prev_possible["_merge"] == "both"
    multi_season_rate = prev_possible.loc[prev_exists_mask, "prev_readiness_score"].notna().mean()
    print(f"Prev readiness available (multi-season players): {multi_season_rate:.2%}")
    if prev_readiness_rate < 0.80 or prev_squad_rate < 0.80:
        print("WARNING: >20% missing prev-season fields. Check join keys.")
        missing = universe[
            universe["prev_readiness_score"].isna() | universe["prev_squad_avg"].isna()
        ].head(10)[["Player", "Squad", "league", "season"]]
        print("\nSample missing rows:")
        print(missing.to_string(index=False))


if __name__ == "__main__":
    main()
