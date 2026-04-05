import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score


INPUT_PATH = "data/processed/player_season_labeled_v0.csv"
OUTPUT_PATH = "outputs/readiness_scores_2024_2025.csv"
OUTPUT_PATH_ALL = "outputs/readiness_scores_all_seasons.csv"


# Load labeled data
df = pd.read_csv(INPUT_PATH)

# Keep only outfield positions
df = df[df["position_group"].isin(["DF", "MF", "FW"])].copy()

# Define features and label
feature_cols = ["Age", "Playing Time_Min", "position_group"]
label_col = "starter_next_season"

# Train/validation split by season
train_df = df[df["season"] == "2022-2023"].copy()
val_df = df[df["season"] == "2023-2024"].copy()
test_df = df[df["season"] == "2024-2025"].copy()

# Drop rows with missing feature/label values
train_df = train_df.dropna(subset=feature_cols + [label_col]).copy()
val_df = val_df.dropna(subset=feature_cols + [label_col]).copy()
test_df = test_df.dropna(subset=feature_cols + [label_col]).copy()

# One-hot encode position
X_train = pd.get_dummies(train_df[feature_cols], columns=["position_group"], drop_first=False)
X_val = pd.get_dummies(val_df[feature_cols], columns=["position_group"], drop_first=False)
X_test = pd.get_dummies(test_df[feature_cols], columns=["position_group"], drop_first=False)

# Align columns in case a position group is missing in one split
X_train, X_val = X_train.align(X_val, join="left", axis=1, fill_value=0)
X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

y_train = train_df[label_col]
y_val = val_df[label_col]
y_test = test_df[label_col]

# Train logistic regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on validation
val_probs = model.predict_proba(X_val)[:, 1]
val_preds = (val_probs >= 0.5).astype(int)

# Metrics on validation
auc = roc_auc_score(y_val, val_probs) if len(y_val.unique()) > 1 else float("nan")
acc = accuracy_score(y_val, val_preds)
pos_rate = y_val.mean() if len(y_val) else 0

print(f"AUC: {auc:.3f}")
print(f"Accuracy: {acc:.3f}")
print(f"Test positive rate: {pos_rate:.3f}")

# Train final model on 2022-2023 + 2023-2024
final_train = df[df["season"].isin(["2022-2023", "2023-2024"])].copy()
final_train = final_train.dropna(subset=feature_cols + [label_col]).copy()
X_final = pd.get_dummies(final_train[feature_cols], columns=["position_group"], drop_first=False)
X_final, X_test = X_final.align(X_test, join="left", axis=1, fill_value=0)
y_final = final_train[label_col]
final_model = LogisticRegression(max_iter=1000)
final_model.fit(X_final, y_final)

# Predict on 2024-2025
test_probs = final_model.predict_proba(X_test)[:, 1]

# Predict on 2022-2023 and 2023-2024 using the final model for consistency
train_final = train_df.dropna(subset=feature_cols + [label_col]).copy()
val_final = val_df.dropna(subset=feature_cols + [label_col]).copy()

X_2022 = pd.get_dummies(train_final[feature_cols], columns=["position_group"], drop_first=False)
X_2023 = pd.get_dummies(val_final[feature_cols], columns=["position_group"], drop_first=False)

X_final, X_2022 = X_final.align(X_2022, join="left", axis=1, fill_value=0)
X_final, X_2023 = X_final.align(X_2023, join="left", axis=1, fill_value=0)

train_probs = final_model.predict_proba(X_2022)[:, 1]
val_probs = final_model.predict_proba(X_2023)[:, 1]

# Save predictions
os.makedirs("outputs", exist_ok=True)
out = test_df[["Player", "Squad", "league", "season"]].copy()
out["predicted_probability"] = test_probs
out.to_csv(OUTPUT_PATH, index=False)

out_all = pd.concat(
    [
        train_final[["Player", "Squad", "league", "season"]].assign(
            readiness_score=train_probs
        ),
        val_final[["Player", "Squad", "league", "season"]].assign(
            readiness_score=val_probs
        ),
        test_df[["Player", "Squad", "league", "season"]].assign(
            readiness_score=test_probs
        ),
    ],
    ignore_index=True,
)
out_all.to_csv(OUTPUT_PATH_ALL, index=False)
