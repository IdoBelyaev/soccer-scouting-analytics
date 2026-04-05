"""
League translation factors v0 (NHLe-style).

Uses same-player, adjacent-season league moves to build source_league → target_league
per-90 translation factors. No complex modeling; light filters (minutes, age) only.
Output: data/processed/league_translation_factors_v0.csv
"""

import os
import warnings

import pandas as pd

# Avoid noisy FutureWarnings from pandas (e.g. downcasting); we use explicit dtypes where it matters
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")


DATA_PATH = "data/processed/player_season_master.csv"
OUTPUT_PATH = "data/processed/league_translation_factors_v0.csv"

TARGET_LEAGUE = "eng Premier League"
MIN_MINUTES_BOTH_SEASONS = 450  # ~5 full 90s each season to reduce noise
MIN_AGE, MAX_AGE = 18, 35  # light age filter
# Shrinkage: pull factor toward 1.0 when n_pairs < N_SHRINK (avoid exploding factors on small n)
N_SHRINK = 25
STATS = [
    ("goals_per90", ["Per 90 Minutes_Gls", "shooting_Per 90 Minutes_Gls"]),
    ("assists_per90", ["Per 90 Minutes_Ast", "shooting_Per 90 Minutes_Ast"]),
    ("shots_per90", ["Standard_Sh/90", "shooting_Standard_Sh/90"]),
]
EPS = 1e-6  # avoid div by zero when applying factors


def _season_start(season_value: object) -> int | None:
    if pd.isna(season_value):
        return None
    s = str(season_value).strip()
    try:
        return int(s.split("-")[0])
    except (IndexError, ValueError):
        return None


def _coalesce_per90(df: pd.DataFrame, col_candidates: list[str]) -> pd.Series:
    out = pd.Series(dtype=float, index=df.index)
    for col in col_candidates:
        if col in df.columns:
            out = out.fillna(pd.to_numeric(df[col], errors="coerce"))
    return out


def _minutes_series(df: pd.DataFrame) -> pd.Series:
    for col in ["Playing Time_Min", "standard_Playing Time_Min", "shooting_Playing Time_Min"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(pd.NA, index=df.index)


def load_master_df(path: str | None = None, safe_mode: bool = False) -> pd.DataFrame:
    """Load and clean master CSV; add season_start, minutes, age, per90 stat columns.
    safe_mode: use engine='python' for read_csv to avoid C parser / binary issues (e.g. segfault 139).
    """
    p = path or DATA_PATH
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing {p}")
    if safe_mode:
        df = pd.read_csv(p, engine="python", low_memory=False)
    else:
        df = pd.read_csv(p, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    if "Rk" in df.columns:
        df = df[pd.to_numeric(df["Rk"], errors="coerce").notna()].copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()
    df["season_start"] = df["season"].apply(_season_start)
    df["minutes"] = _minutes_series(df)
    df["age"] = pd.to_numeric(df.get("Age", df.get("standard_Age")), errors="coerce")
    for stat_key, col_cands in STATS:
        df[stat_key] = _coalesce_per90(df, col_cands)
    return df.sort_values(["Player", "season_start"]).reset_index(drop=True)


def compute_factors(
    df: pd.DataFrame,
    min_minutes_both_seasons: int = MIN_MINUTES_BOTH_SEASONS,
    min_age: int = MIN_AGE,
    max_age: int = MAX_AGE,
    safe_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Find league-changer pairs and compute translation factors.

    Returns (pairs_df, factors_df). pairs_df has one row per transition with *_from, *_to columns.
    factors_df has source_league, target_league, stat, factor, n_pairs.
    safe_mode: avoid groupby for factor aggregation; use manual loops (reduces segfault risk).
    """
    pairs = []
    if safe_mode:
        players = df["Player"].unique().tolist()
        for player in players:
            grp = df[df["Player"] == player].sort_values("season_start")
            grp = grp.reset_index(drop=True)
            for i in range(len(grp) - 1):
                row_t = grp.iloc[i]
                row_t1 = grp.iloc[i + 1]
                start_t = row_t["season_start"]
                start_t1 = row_t1["season_start"]
                if start_t1 is None or start_t is None or start_t1 != start_t + 1:
                    continue
                league_t, league_t1 = row_t["league"], row_t1["league"]
                if league_t == league_t1:
                    continue
                min_t = row_t["minutes"]
                min_t1 = row_t1["minutes"]
                if pd.isna(min_t) or pd.isna(min_t1) or min_t < min_minutes_both_seasons or min_t1 < min_minutes_both_seasons:
                    continue
                age_t = row_t["age"]
                if pd.notna(age_t) and (age_t < min_age or age_t > max_age):
                    continue
                pairs.append({
                    "Player": player,
                    "source_league": league_t,
                    "target_league": league_t1,
                    "season_from": row_t["season"],
                    "season_to": row_t1["season"],
                    **{f"{k}_from": row_t[k] for k, _ in STATS},
                    **{f"{k}_to": row_t1[k] for k, _ in STATS},
                })
    else:
        for player, grp in df.groupby("Player", sort=False):
            grp = grp.sort_values("season_start")
            for i in range(len(grp) - 1):
                row_t = grp.iloc[i]
                row_t1 = grp.iloc[i + 1]
                start_t = grp.iloc[i]["season_start"]
                start_t1 = grp.iloc[i + 1]["season_start"]
                if start_t1 is None or start_t is None or start_t1 != start_t + 1:
                    continue
                league_t = row_t["league"]
                league_t1 = row_t1["league"]
                if league_t == league_t1:
                    continue
                min_t = row_t["minutes"]
                min_t1 = row_t1["minutes"]
                if pd.isna(min_t) or pd.isna(min_t1) or min_t < min_minutes_both_seasons or min_t1 < min_minutes_both_seasons:
                    continue
                age_t = row_t["age"]
                if pd.notna(age_t) and (age_t < min_age or age_t > max_age):
                    continue
                pairs.append({
                    "Player": player,
                    "source_league": league_t,
                    "target_league": league_t1,
                    "season_from": row_t["season"],
                    "season_to": row_t1["season"],
                    **{f"{k}_from": row_t[k] for k, _ in STATS},
                    **{f"{k}_to": row_t1[k] for k, _ in STATS},
                })

    pairs_df = pd.DataFrame(pairs) if pairs else pd.DataFrame()

    if not pairs:
        factors_df = pd.DataFrame(columns=["source_league", "target_league", "stat", "factor", "factor_shrunk", "n_pairs", "n_unique_players"])
        return pairs_df, factors_df

    def _append_factors(grp, src, tgt):
        n_pairs = len(grp)
        n_unique_players = grp["Player"].nunique() if "Player" in grp.columns else n_pairs
        weight = min(1.0, n_pairs / N_SHRINK)  # shrinkage toward 1.0 when n small
        for stat_key, _ in STATS:
            from_col = f"{stat_key}_from"
            to_col = f"{stat_key}_to"
            from_vals = pd.to_numeric(grp[from_col], errors="coerce")
            to_vals = pd.to_numeric(grp[to_col], errors="coerce")
            ratio = to_vals / (from_vals + EPS)
            ratio = ratio[ratio.notna() & ratio.gt(0) & ratio.lt(100)]
            factor_raw = float(ratio.median()) if len(ratio) > 0 else 1.0
            factor_shrunk = factor_raw * weight + 1.0 * (1.0 - weight)
            rows_out.append({
                "source_league": src,
                "target_league": tgt,
                "stat": stat_key,
                "factor": round(factor_raw, 4),
                "factor_shrunk": round(factor_shrunk, 4),
                "n_pairs": n_pairs,
                "n_unique_players": n_unique_players,
            })

    rows_out = []
    if safe_mode:
        seen = set()
        for _, row in pairs_df.iterrows():
            key = (row["source_league"], row["target_league"])
            if key in seen:
                continue
            seen.add(key)
            src, tgt = key
            grp = pairs_df[(pairs_df["source_league"] == src) & (pairs_df["target_league"] == tgt)]
            _append_factors(grp, src, tgt)
    else:
        for (src, tgt), grp in pairs_df.groupby(["source_league", "target_league"]):
            _append_factors(grp, src, tgt)

    factors_df = pd.DataFrame(rows_out)
    return pairs_df, factors_df


def main() -> None:
    df = load_master_df()
    _, factors_df = compute_factors(df, min_minutes_both_seasons=MIN_MINUTES_BOTH_SEASONS)
    if factors_df.empty:
        pd.DataFrame(columns=["source_league", "target_league", "stat", "factor", "factor_shrunk", "n_pairs", "n_unique_players"]).to_csv(
            OUTPUT_PATH, index=False
        )
        print("No league-changer pairs found; wrote empty factors file.")
        return
    factors_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH} with {len(factors_df)} factor rows.")
    print(factors_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
