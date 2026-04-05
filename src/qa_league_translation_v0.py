"""
QA for league translation v0: factor table, player spot checks, stability, warnings.

Run from project root: python src/qa_league_translation_v0.py [--safe]

--safe: use Python CSV engine and loop-based logic to avoid segfaults (slower but crash-resistant).
"""

import faulthandler
import os
import platform
import random
import sys

# Enable as early as possible to get a traceback on segfault
faulthandler.enable()

print("QA League Translation v0", flush=True)
print("Python:", sys.version, flush=True)
print("Platform:", platform.platform(), flush=True)
try:
    import numpy as np
    print("numpy:", np.__version__, flush=True)
except Exception as e:
    print("numpy import failed:", e, flush=True)
try:
    import pandas as pd
    print("pandas:", pd.__version__, flush=True)
except Exception as e:
    print("pandas import failed:", e, flush=True)
    sys.exit(1)

print("\n--- If this script crashes (exit 139 / segfault), try ONE of these ---", flush=True)
print("""
  pip/venv fix:
    pip uninstall -y numpy pandas pyarrow
    pip install --no-cache-dir -U numpy pandas
    pip install --no-cache-dir -U pyarrow

  conda fix (if using conda):
    conda install -y numpy pandas pyarrow

  Then run again. If it still crashes, run with --safe:
    python src/qa_league_translation_v0.py --safe
""", flush=True)
print("---", flush=True)

# Project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SAFE_MODE = "--safe" in sys.argv

print("STEP 0: importing project modules...", flush=True)
from src.build_league_translation_v0 import (
    STATS,
    TARGET_LEAGUE,
    compute_factors,
    load_master_df,
)
from src.league_translation_v0 import (
    TARGET_LEAGUE_DEFAULT,
    get_n_transitions_for_pair,
    get_per90_from_row,
    translate_per90,
    translation_confidence,
)
print("STEP 0: imports ok", flush=True)

MIN_N_TRANSITIONS_WARN = 15
TRANSLATED_GOALS_90_ABSURD = 1.0
TRANSLATED_SHOTS_90_ABSURD = 10.0
MIN_MINUTES_SMALL_SAMPLE = 300
MIN_MINUTES_TOP10 = 450  # default Top 10 uses minutes >= this (or 300 minimum)
RANDOM_SEED = 42


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def _warn(msg: str) -> None:
    print(f"  [WARNING] {msg}")


def _build_factor_pivot_safe(factors_df: pd.DataFrame):
    """Build league-pair table without pivot_table (safe mode). Uses factor_shrunk, n_unique_players."""
    out = []
    seen = set()
    for _, row in factors_df.iterrows():
        key = (row["source_league"], row["target_league"])
        if key in seen:
            continue
        seen.add(key)
        sub = factors_df[
            (factors_df["source_league"] == row["source_league"])
            & (factors_df["target_league"] == row["target_league"])
        ]
        r = {
            "source_league": row["source_league"],
            "target_league": row["target_league"],
            "n_pairs": int(row["n_pairs"]),
            "n_unique_players": int(sub.iloc[0].get("n_unique_players", row["n_pairs"])),
        }
        for _, srow in sub.iterrows():
            r[str(srow["stat"])] = srow.get("factor_shrunk", srow["factor"])
        out.append(r)
    return pd.DataFrame(out) if out else pd.DataFrame()


def run_league_pair_factor_table(
    pairs_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    safe_mode: bool,
) -> None:
    """Print source_league → target_league with n, factors, median before/after."""
    _section("1. League-pair factor table (source → target)")

    if factors_df.empty:
        print("No factors (no league-changer pairs).")
        return

    if safe_mode:
        pivot = _build_factor_pivot_safe(factors_df)
    else:
        val_col = "factor_shrunk" if "factor_shrunk" in factors_df.columns else "factor"
        index_cols = ["source_league", "target_league", "n_pairs"]
        if "n_unique_players" in factors_df.columns:
            index_cols.append("n_unique_players")
        pivot = factors_df.pivot_table(
            index=index_cols,
            columns="stat",
            values=val_col,
            aggfunc="first",
        ).reset_index()
        if "n_unique_players" not in pivot.columns and "n_unique_players" in factors_df.columns:
            uniq = factors_df[["source_league", "target_league", "n_unique_players"]].drop_duplicates()
            pivot = pivot.merge(uniq, on=["source_league", "target_league"], how="left")

    # Sort by n_pairs descending
    pivot = pivot.sort_values("n_pairs", ascending=False).reset_index(drop=True)

    for _, row in pivot.iterrows():
        src = row["source_league"]
        tgt = row["target_league"]
        n = int(row["n_pairs"])
        n_uniq = int(row.get("n_unique_players", n))
        # Sample confidence for factor (pair-level): high n>=25, medium n>=15, else low
        sample_conf = "high" if n >= 25 else ("medium" if n >= 15 else "low")
        line = f"  {src} → {tgt}  (n_transitions = {n}, n_unique_players = {n_uniq}) [sample: {sample_conf}]"
        if n < MIN_N_TRANSITIONS_WARN:
            line += "  [WARNING: n < 15]"
        print(line)
        g = row.get("goals_per90")
        a = row.get("assists_per90")
        s = row.get("shots_per90")
        gf = f"{g:.4f}" if pd.notna(g) else "—"
        af = f"{a:.4f}" if pd.notna(a) else "—"
        sf = f"{s:.4f}" if pd.notna(s) else "—"
        print(f"    factors (shrunk toward 1.0 when n small): goals/90 = {gf}, assists/90 = {af}, shots/90 = {sf}")

        if not pairs_df.empty:
            grp = pairs_df[(pairs_df["source_league"] == src) & (pairs_df["target_league"] == tgt)]
            if len(grp) > 0:
                for stat_key, _ in STATS:
                    from_col = f"{stat_key}_from"
                    to_col = f"{stat_key}_to"
                    if from_col in grp.columns and to_col in grp.columns:
                        med_from = pd.to_numeric(grp[from_col], errors="coerce").median()
                        med_to = pd.to_numeric(grp[to_col], errors="coerce").median()
                        print(f"    median {stat_key}: before = {med_from:.3f}, after = {med_to:.3f}")
        print()


def run_player_spot_checks(
    df: pd.DataFrame,
    factors_df: pd.DataFrame,
    target_league: str,
) -> None:
    """Top 10 and random 10 by translated goals/90; name, age, minutes, source league, source per90, translated per90."""
    _section("2. Player-level spot checks (translated into Premier League)")

    rows = []
    for idx, row in df.iterrows():
        league = row.get("league")
        if pd.isna(league) or str(league).strip() == "":
            continue
        per90 = get_per90_from_row(row)
        if per90.get("goals_per90") is None and per90.get("assists_per90") is None and per90.get("shots_per90") is None:
            continue
        translated = translate_per90(str(league), per90, target_league, factors_df=factors_df)
        minutes = pd.to_numeric(row.get("minutes"), errors="coerce")
        age = row.get("age") if "age" in row.index else pd.to_numeric(row.get("Age"), errors="coerce")
        n_trans = get_n_transitions_for_pair(factors_df, str(league), target_league)
        conf = translation_confidence(float(minutes) if pd.notna(minutes) else None, n_trans)
        rows.append({
            "Player": row.get("Player"),
            "age": age,
            "minutes": minutes,
            "source_league": league,
            "season": row.get("season"),
            "n_transitions": n_trans,
            "confidence": conf,
            "goals_per90": per90.get("goals_per90"),
            "assists_per90": per90.get("assists_per90"),
            "shots_per90": per90.get("shots_per90"),
            "trans_goals_per90": translated.get("goals_per90"),
            "trans_assists_per90": translated.get("assists_per90"),
            "trans_shots_per90": translated.get("shots_per90"),
        })

    if not rows:
        print("No player-seasons with per90 data.")
        return

    pl = pd.DataFrame(rows)
    pl = pl.sort_values("trans_goals_per90", ascending=False, na_position="last")

    def _fmt_row(r: pd.Series, prefix: str = "") -> None:
        mins = r["minutes"]
        if pd.isna(mins):
            mins_str = "—"
        else:
            mins_str = f"{int(mins)}"
        if pd.notna(mins) and mins < MIN_MINUTES_SMALL_SAMPLE:
            _warn(f"minutes {int(mins)} < {MIN_MINUTES_SMALL_SAMPLE} (small sample)")
        tg = r.get("trans_goals_per90")
        ts = r.get("trans_shots_per90")
        if tg is not None and tg > TRANSLATED_GOALS_90_ABSURD:
            _warn(f"translated goals/90 = {tg:.2f} > {TRANSLATED_GOALS_90_ABSURD}")
        if ts is not None and ts > TRANSLATED_SHOTS_90_ABSURD:
            _warn(f"translated shots/90 = {ts:.2f} > {TRANSLATED_SHOTS_90_ABSURD} (absurd?)")
        conf_label = r.get("confidence", "low")
        n_trans = r.get("n_transitions", 0)
        print(f"  {prefix}{r['Player']} | age={r['age']} | min={mins_str} | {r['source_league']} | n_trans={n_trans} [confidence: {conf_label}]")
        g, a, s = r["goals_per90"], r["assists_per90"], r["shots_per90"]
        gs = f"{g:.2f}" if pd.notna(g) else "—"
        as_ = f"{a:.2f}" if pd.notna(a) else "—"
        ss = f"{s:.2f}" if pd.notna(s) else "—"
        print(f"    source per90: G={gs}, A={as_}, Sh={ss}")
        tg, ta, ts = r["trans_goals_per90"], r["trans_assists_per90"], r["trans_shots_per90"]
        tgs = f"{tg:.2f}" if pd.notna(tg) else "—"
        tas = f"{ta:.2f}" if pd.notna(ta) else "—"
        tss = f"{ts:.2f}" if pd.notna(ts) else "—"
        print(f"    translated per90: G={tgs}, A={tas}, Sh={tss}")

    pl_filtered = pl[pl["minutes"] >= MIN_MINUTES_TOP10].copy()
    print(f"--- Top 10 by translated goals/90 (minutes >= {MIN_MINUTES_TOP10}) ---")
    for i, r in pl_filtered.head(10).iterrows():
        _fmt_row(r)

    print(f"\n--- Top 10 (no minutes filter) ---")
    for i, r in pl.head(10).iterrows():
        _fmt_row(r)

    print("\n--- Random 10 (translated into Premier League) ---")
    random.seed(RANDOM_SEED)
    if len(pl) <= 10:
        sample = pl
    else:
        sample = pl.sample(n=10, random_state=RANDOM_SEED)
    for i, r in sample.iterrows():
        _fmt_row(r)


def run_stability_checks(df: pd.DataFrame, pairs_df_450: pd.DataFrame, safe_mode: bool) -> None:
    """Recompute factors at min_minutes = 300, 600, 900; show how factors change."""
    _section("3. Stability: factors across min-transition-minute thresholds")

    thresholds = [300, 450, 600, 900]
    all_factors = []
    for thresh in thresholds:
        _, factors_df = compute_factors(df, min_minutes_both_seasons=thresh, safe_mode=safe_mode)
        factors_df = factors_df.copy()
        factors_df["min_minutes"] = thresh
        all_factors.append(factors_df)

    if not all_factors or all_factors[0].empty:
        print("No factors at any threshold.")
        return

    combined = pd.concat(all_factors, ignore_index=True)
    if combined.empty:
        print("No factors at any threshold.")
        return

    if safe_mode:
        # Manual pivot without groupby: iterate and collect by (src, tgt, stat) and (src, tgt)
        factor_keys = {}
        n_keys = {}
        for _, x in combined.iterrows():
            src, tgt, stat = x["source_league"], x["target_league"], x["stat"]
            key = (src, tgt, stat)
            if key not in factor_keys:
                factor_keys[key] = {"source_league": src, "target_league": tgt, "stat": stat}
            factor_keys[key][x["min_minutes"]] = x["factor"]
            nkey = (src, tgt)
            if nkey not in n_keys:
                n_keys[nkey] = {"source_league": src, "target_league": tgt}
            n_keys[nkey][x["min_minutes"]] = x["n_pairs"]
        pivot = pd.DataFrame(list(factor_keys.values()))
        print("Factors by threshold (300 / 450 / 600 / 900):")
        print(pivot.to_string())
        n_pivot = pd.DataFrame(list(n_keys.values()))
        print("\nn_pairs by threshold:")
        print(n_pivot.to_string())
    else:
        pivot = combined.pivot_table(
            index=["source_league", "target_league", "stat"],
            columns="min_minutes",
            values="factor",
            aggfunc="first",
        )
        n_df = combined[["source_league", "target_league", "min_minutes", "n_pairs"]].drop_duplicates()
        n_pivot = n_df.pivot_table(
            index=["source_league", "target_league"],
            columns="min_minutes",
            values="n_pairs",
            aggfunc="first",
        )
        print("Factors by threshold (300 / 450 / 600 / 900):")
        print(pivot.to_string())
        print("\nn_pairs by threshold:")
        print(n_pivot.to_string())


def run_warnings_summary(
    factors_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
) -> None:
    """Summarise warnings: n < 15, extreme translated values (handled in spot checks), low minutes."""
    _section("4. Warnings summary")

    small_n = factors_df[factors_df["n_pairs"] < MIN_N_TRANSITIONS_WARN]
    if len(small_n) > 0:
        pairs_unique = small_n.drop_duplicates(subset=["source_league", "target_league"])[["source_league", "target_league", "n_pairs"]]
        print(f"  League pairs with n_transitions < {MIN_N_TRANSITIONS_WARN}:")
        for _, r in pairs_unique.iterrows():
            print(f"    {r['source_league']} → {r['target_league']}: n = {r['n_pairs']}")
    else:
        print(f"  No league pairs with n < {MIN_N_TRANSITIONS_WARN}.")

    print(f"\n  Other checks (see spot checks above):")
    print(f"    - translated goals/90 > {TRANSLATED_GOALS_90_ABSURD} → flagged")
    print(f"    - translated shots/90 > {TRANSLATED_SHOTS_90_ABSURD} → flagged as absurd")
    print(f"    - player minutes < {MIN_MINUTES_SMALL_SAMPLE} → small-sample caution")


def main() -> None:
    data_path = os.path.join(ROOT, "data", "processed", "player_season_master.csv")
    if not os.path.exists(data_path):
        print(f"Missing {data_path}")
        return

    print("STEP 1: loading master CSV (safe_mode=%s)..." % SAFE_MODE, flush=True)
    df = load_master_df(data_path, safe_mode=SAFE_MODE)
    print("STEP 1: loaded master shape=%s" % str(df.shape), flush=True)

    print("STEP 2: computing factors (min_minutes=450)...", flush=True)
    pairs_df, factors_df = compute_factors(df, min_minutes_both_seasons=450, safe_mode=SAFE_MODE)
    print("STEP 2: factors computed pairs=%s factors=%s" % (len(pairs_df), len(factors_df)), flush=True)

    print("STEP 3: league-pair factor table...", flush=True)
    run_league_pair_factor_table(pairs_df, factors_df, SAFE_MODE)

    print("STEP 4: player spot checks...", flush=True)
    run_player_spot_checks(df, factors_df, TARGET_LEAGUE_DEFAULT)

    print("STEP 5: stability checks...", flush=True)
    run_stability_checks(df, pairs_df, SAFE_MODE)

    print("STEP 6: warnings summary...", flush=True)
    run_warnings_summary(factors_df, pairs_df)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
