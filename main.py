import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# 1. Load the CSV
csv_path = "data/players.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(
        f"Missing CSV at {csv_path}. Place your file there or update csv_path."
    )
df = pd.read_csv(csv_path)

# 2. Ensure season is numeric for easy lookups
df["season"] = pd.to_numeric(df["season"], errors="coerce")

# 3. Placeholder league -> tier mapping (1 = strongest, 4 = weakest)
league_to_tier = {
    "Premier League": 1,
    "La Liga": 1,
    "Bundesliga": 1,
    "Serie A": 1,
    "Ligue 1": 2,
    "Eredivisie": 2,
    "Primeira Liga": 2,
    "Jupiler Pro League": 3,
    "MLS": 3,
    "Other": 4,
}

# 4. Add league_tier column (default to Tier 4 if unknown)
df["league_tier"] = df["league"].map(league_to_tier).fillna(4).astype(int)

# 5. Create label: big_team_ready_2y
#    A player-season is positive if the same player reaches a Tier 1 league
#    in either of the next two seasons with minutes >= 900.
df["big_team_ready_2y"] = 0
for player, group in df.groupby("player_name"):
    group = group.sort_values("season")
    tier1_seasons = set(
        group.loc[
            (group["league_tier"] == 1) & (group["minutes"] >= 900), "season"
        ].dropna()
    )
    labels = []
    for _, row in group.iterrows():
        if pd.isna(row["season"]):
            labels.append(0)
            continue
        next_two = {row["season"] + 1, row["season"] + 2}
        labels.append(1 if len(tier1_seasons.intersection(next_two)) > 0 else 0)
    df.loc[group.index, "big_team_ready_2y"] = labels

# 6. Build features
df["log_market_value_eur"] = np.log1p(df["market_value_eur"])
feature_cols = ["age", "minutes", "league_tier", "log_market_value_eur"]
model_df = df.dropna(subset=feature_cols + ["big_team_ready_2y", "season"])

# 7. Train a logistic regression model
X = model_df[feature_cols]
y = model_df["big_team_ready_2y"]
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# 8. Score the most recent season
most_recent_season = model_df["season"].max()
scoring_df = model_df.loc[model_df["season"] == most_recent_season].copy()
scoring_df["predicted_probability"] = model.predict_proba(
    scoring_df[feature_cols]
)[:, 1]

# 9. Save shortlist CSV
os.makedirs("outputs", exist_ok=True)
shortlist = scoring_df[
    ["player_name", "league", "age", "minutes", "predicted_probability"]
]
shortlist.to_csv("outputs/shortlist.csv", index=False)

