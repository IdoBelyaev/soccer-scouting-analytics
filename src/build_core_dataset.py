import pandas as pd


INPUT_PATH = "data/processed/player_season_master.csv"
OUTPUT_PATH = "data/processed/player_season_core.csv"


# This script builds a minimal, clean core dataset for Tier-2 logic.
df = pd.read_csv(INPUT_PATH)

# Remove placeholder league rows
df = df[df["league"] != "Comp"].copy()

# Fully exclude goalkeepers
df = df[df["Pos"] != "GK"].copy()

# Normalize positions into a simple group
def position_group(pos: str) -> str | None:
    if pd.isna(pos):
        return None
    base = str(pos).split(",")[0].strip()
    return base if base in {"DF", "MF", "FW"} else None


df["position_group"] = df["Pos"].apply(position_group)

# Keep only the core columns needed for labeling and analysis
core_cols = [
    "Player",
    "Squad",
    "league",
    "season",
    "Pos",
    "position_group",
    "Age",
    "Playing Time_Min",
    "Playing Time_MP",
    "Playing Time_Starts",
    "Standard_Gls",
]
core = df[core_cols].copy()

# Save the core dataset
core.to_csv(OUTPUT_PATH, index=False)
