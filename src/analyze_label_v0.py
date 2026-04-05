import pandas as pd


INPUT_PATH = "data/processed/player_season_labeled_v0.csv"


def age_bucket(age: float) -> str:
    if pd.isna(age):
        return "unknown"
    if age <= 21:
        return "<=21"
    if 22 <= age <= 25:
        return "22-25"
    if 26 <= age <= 29:
        return "26-29"
    return "30+"


def minutes_bucket(minutes: float) -> str:
    if pd.isna(minutes):
        return "unknown"
    if minutes < 300:
        return "<300"
    if 300 <= minutes < 900:
        return "300-900"
    if 900 <= minutes < 1800:
        return "900-1800"
    return "1800+"


df = pd.read_csv(INPUT_PATH)

# Build buckets
df["age_bucket"] = df["Age"].apply(age_bucket)
df["minutes_bucket"] = df["Playing Time_Min"].apply(minutes_bucket)

print("\nPositive rate by age bucket")
age_table = (
    df.groupby("age_bucket")["starter_next_season"]
    .mean()
    .reset_index()
    .rename(columns={"starter_next_season": "positive_rate"})
)
print(age_table.to_string(index=False))

print("\nPositive rate by minutes bucket")
minutes_table = (
    df.groupby("minutes_bucket")["starter_next_season"]
    .mean()
    .reset_index()
    .rename(columns={"starter_next_season": "positive_rate"})
)
print(minutes_table.to_string(index=False))

print("\nPositive rate by position_group")
pos_table = (
    df.groupby("position_group")["starter_next_season"]
    .mean()
    .reset_index()
    .rename(columns={"starter_next_season": "positive_rate"})
    .sort_values("positive_rate", ascending=False)
)
print(pos_table.to_string(index=False))
