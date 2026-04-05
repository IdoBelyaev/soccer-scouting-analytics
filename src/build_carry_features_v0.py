import pandas as pd


INPUT_PATH = "data/processed/player_season_master.csv"
OUTPUT_PATH = "data/processed/player_season_with_carry.csv"


def position_group(pos: str) -> str | None:
    if pd.isna(pos):
        return None
    base = str(pos).split(",")[0].strip()
    return base if base in {"DF", "MF", "FW"} else None


df = pd.read_csv(INPUT_PATH)

# Exclude goalkeepers and set position_group
df = df[df["Pos"] != "GK"].copy()
df["position_group"] = df["Pos"].apply(position_group)

# Total outfield minutes per squad/season
df["Playing Time_Min"] = pd.to_numeric(df["Playing Time_Min"], errors="coerce")
team_minutes = (
    df.groupby(["Squad", "season"], dropna=False)["Playing Time_Min"]
    .sum()
    .rename("total_outfield_minutes")
)
df = df.join(team_minutes, on=["Squad", "season"])
df["minutes_share"] = df["Playing Time_Min"] / df["total_outfield_minutes"]

# Involvement stats to use for percentiles (use only if present)
involvement_cols = [
    col
    for col in ["Standard_Sh", "Standard_SoT", "Performance_Ast", "Standard_Gls"]
    if col in df.columns
]

for col in involvement_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[f"{col}_pct"] = (
        df.groupby(["Squad", "season"], dropna=False)[col]
        .rank(pct=True)
    )

# Carry score v0: equal weights of minutes_share + available percentiles
score_inputs = ["minutes_share"] + [f"{c}_pct" for c in involvement_cols]
df["carry_score_v0"] = df[score_inputs].mean(axis=1)

# Keep Team Success_PPM if available
keep_cols = [
    "Player",
    "Squad",
    "league",
    "season",
    "Pos",
    "position_group",
    "Age",
    "Playing Time_Min",
    "minutes_share",
    "carry_score_v0",
    "total_outfield_minutes",
]
if "Team Success_PPM" in df.columns:
    keep_cols.append("Team Success_PPM")

df[keep_cols].to_csv(OUTPUT_PATH, index=False)
