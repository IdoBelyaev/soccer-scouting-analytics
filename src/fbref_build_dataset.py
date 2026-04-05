import os
import re
import random
import time
from io import StringIO
import html as html_lib

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

RAW_HTML_DIR = "data/raw_html"
RAW_OUT_DIR = "data/raw"
PROCESSED_OUT = "data/processed/big5_combined.csv"
MASTER_OUT = "data/processed/player_season_master.csv"

SEASONS = ["2022-2023", "2023-2024", "2024-2025"]

TABLES = [
    {
        "key": "standard",
        "stat_type": "standard",
        "path": "stats/players/Big-5-European-Leagues-Stats",
        "include": ["stats (players)"],
        "exclude": ["misc", "miscellaneous", "shooting", "keepers", "playing time"],
    },
    {
        "key": "shooting",
        "stat_type": "shooting",
        "path": "shooting/players/Big-5-European-Leagues-Stats",
        "include": ["shooting"],
        "exclude": [],
    },
    {
        "key": "keepers",
        "stat_type": "keepers",
        "path": "keepers/players/Big-5-European-Leagues-Stats",
        "include": ["keepers"],
        "exclude": [],
    },
    {
        "key": "misc",
        "stat_type": "misc",
        "path": "misc/players/Big-5-European-Leagues-Stats",
        "include": ["misc"],
        "exclude": [],
    },
    {
        "key": "playing_time",
        "stat_type": "playing_time",
        "path": "playingtime/players/Big-5-European-Leagues-Stats",
        "include": ["playing time"],
        "exclude": [],
    },
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://fbref.com/",
}


def normalize_html(html_text: str) -> str:
    # If the file is a browser "view-source" wrapper, reconstruct raw HTML
    if "line-content" in html_text and "html-tag" in html_text:
        soup = BeautifulSoup(html_text, "html.parser")
        lines = []
        for cell in soup.select("td.line-content"):
            line = html_lib.unescape(cell.get_text())
            lines.append(line)
        return "\n".join(lines)
    return html_text


def has_player_column(df: pd.DataFrame) -> bool:
    if "Player" in df.columns:
        return True
    if isinstance(df.columns, pd.MultiIndex):
        return "Player" in df.columns.get_level_values(0) or "Player" in df.columns.get_level_values(1)
    return False


def extract_player_table(html_text: str) -> pd.DataFrame | None:
    # Try direct tables first
    try:
        tables = pd.read_html(StringIO(html_text), flavor="bs4")
    except ValueError:
        tables = []
    for table in tables:
        if has_player_column(table):
            return table

    # Then try tables hidden inside HTML comments (FBref pattern)
    soup = BeautifulSoup(html_text, "html.parser")
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        if "<table" not in comment:
            continue
        try:
            comment_tables = pd.read_html(StringIO(comment), flavor="bs4")
        except ValueError:
            continue
        for table in comment_tables:
            if has_player_column(table):
                return table
    return None


def infer_stat_type(filename: str) -> str:
    name = filename.lower()
    if "shooting" in name:
        return "shooting"
    if "keepers" in name:
        return "keepers"
    if "keeper" in name:
        return "keepers"
    return "standard"


def infer_season(filename: str) -> str | None:
    match = re.search(r"(20\d{2}-20\d{2})", filename)
    return match.group(1) if match else None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        normalized = []
        for col in df.columns:
            parts = [str(x).strip() for x in col if str(x) != "nan" and str(x).strip()]
            if len(parts) == 2 and parts[0].startswith("Unnamed"):
                normalized.append(parts[1])
            else:
                normalized.append("_".join(parts))
        df.columns = normalized
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    return df


def find_local_html(season: str, include: list[str], exclude: list[str]) -> str | None:
    if not os.path.exists(RAW_HTML_DIR):
        return None
    season_lower = season.lower()
    for filename in os.listdir(RAW_HTML_DIR):
        if not filename.endswith(".html"):
            continue
        name = filename.lower()
        if season_lower not in name:
            continue
        if any(excl in name for excl in exclude):
            continue
        if all(inc in name for inc in include):
            return os.path.join(RAW_HTML_DIR, filename)
    return None


def fetch_html(season: str, table: dict) -> tuple[str, str] | None:
    url = f"https://fbref.com/en/comps/Big5/{season}/{table['path']}"
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://fbref.com", timeout=30)
        resp = session.get(url, timeout=30)
        if resp.status_code == 403:
            raise requests.HTTPError("403")
        resp.raise_for_status()
        time.sleep(random.uniform(3, 8))
        return resp.text, url
    except Exception:
        local_path = find_local_html(season, table["include"], table["exclude"])
        if not local_path:
            return None
        with open(local_path, "r", encoding="utf-8") as f:
            return f.read(), os.path.basename(local_path)


def main() -> None:
    os.makedirs(RAW_OUT_DIR, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs(RAW_HTML_DIR, exist_ok=True)

    all_tables = []
    missing = []
    for season in SEASONS:
        for table_def in TABLES:
            result = fetch_html(season, table_def)
            if result is None:
                missing.append(f"{season} {table_def['key']}")
                continue
            html_text, source_label = result
            html_text = normalize_html(html_text)

            table = extract_player_table(html_text)
            if table is None:
                raise ValueError(f"No player table found for {season} {table_def['key']}")

            table = table.copy()
            table = normalize_columns(table)
            table["source_file"] = source_label
            table["stat_type"] = table_def["stat_type"]
            table["season"] = season

            out_name = f"{season}_{table_def['key']}"
            out_path = os.path.join(RAW_OUT_DIR, f"{out_name}.csv")
            table.to_csv(out_path, index=False)

            all_tables.append(table)

    if not all_tables:
        raise FileNotFoundError("No tables were loaded. Check data/raw_html.")

    # Normalize schema across all tables
    all_columns = []
    for table in all_tables:
        for col in table.columns:
            if col not in all_columns:
                all_columns.append(col)
    all_tables = [table.reindex(columns=all_columns) for table in all_tables]
    combined = pd.concat(all_tables, ignore_index=True)
    combined.to_csv(PROCESSED_OUT, index=False)

    # Build player-season master table (standard spine)
    for col in ["Player", "Squad", "Comp", "season", "stat_type"]:
        if col not in combined.columns:
            combined[col] = pd.NA
    combined = combined.dropna(subset=["Player", "Squad", "Comp", "season"])
    combined = combined.rename(columns={"Comp": "league"})
    combined = combined[combined["stat_type"] != "keepers"].copy()

    keys = ["Player", "Squad", "league", "season"]
    standard = combined[combined["stat_type"] == "standard"].copy()
    standard = standard.drop(columns=["stat_type", "source_file"])
    standard = standard.drop_duplicates(subset=keys)

    required_standard_cols = [
        "standard_Age",
        "standard_Pos",
        "standard_Playing Time_Min",
        "standard_Playing Time_MP",
        "standard_Playing Time_Starts",
    ]
    for col in required_standard_cols:
        if col not in standard.columns:
            standard[col] = pd.NA

    master = standard

    for stat_type in ["shooting", "misc", "playing_time"]:
        df_type = combined[combined["stat_type"] == stat_type].copy()
        if df_type.empty:
            continue
        df_type = df_type.drop(columns=["stat_type", "source_file"])
        cols_to_prefix = [c for c in df_type.columns if c not in keys]
        df_type = df_type.rename(columns={c: f"{stat_type}_{c}" for c in cols_to_prefix})
        df_type = df_type.drop_duplicates(subset=keys)
        master = master.merge(df_type, on=keys, how="left")

    master.to_csv(MASTER_OUT, index=False)


if __name__ == "__main__":
    main()
