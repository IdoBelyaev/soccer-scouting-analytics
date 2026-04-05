import pandas as pd


INPUT_PATH = "data/processed/player_season_core.csv"
OUTPUT_PATH = "data/processed/player_season_labeled_v0.csv"


def season_start_year(season: str) -> int | None:
    # Seasons are stored as "YYYY-YYYY". Extract the first year.
    try:
        return int(season.split("-")[0])
    except Exception:
        return None


# Load core data
df = pd.read_csv(INPUT_PATH)

# Compute season start year for ordering and next-season lookup
df["season_start"] = df["season"].apply(season_start_year)

# Build a lookup: (Player, season_start) -> minutes
minutes_lookup = (
    df[["Player", "season_start", "Playing Time_Min"]]
    .dropna(subset=["Player", "season_start"])
    .set_index(["Player", "season_start"])["Playing Time_Min"]
    .to_dict()
)


def next_season_label(row: pd.Series) -> int:
    # Label is 1 if the player has >=900 minutes in the next season.
    next_key = (row["Player"], row["season_start"] + 1)
    next_minutes = minutes_lookup.get(next_key)
    return 1 if next_minutes is not None and next_minutes >= 900 else 0


# Create the label
df["starter_next_season"] = df.apply(next_season_label, axis=1)

# Drop helper column and save
df = df.drop(columns=["season_start"])
df.to_csv(OUTPUT_PATH, index=False)

# Print summary stats
total_rows = len(df)
positive_rate = df["starter_next_season"].mean() if total_rows else 0
print(f"Rows: {total_rows}")
print(f"starter_next_season positive rate: {positive_rate:.3f}")
