"""
Phase 2: Build training_dataset_v2.parquet
Features: ELO ratings, FIFA rankings, Form, Squad Strength, Tournament Flags, Target
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from datetime import datetime, timedelta
import os

BASE = "File Path"
OUTPUT = os.path.join(BASE, "output")
REG = os.path.join(OUTPUT, "WorldCup_Player_Registry.xlsx")
MASTER = os.path.join(BASE, "Master Data.xlsx")
FIFA = os.path.join(BASE, "FIFA Rankings.xlsx")
PARQUET = os.path.join(OUTPUT, "training_dataset_v2.parquet")

print("=" * 70)
print("PHASE 2: BUILD TRAINING DATASET v2")
print("=" * 70)

# 1. Load country name mappings

print("\n1. Loading country mappings...")
countries_df = pd.read_excel(MASTER, sheet_name="Countries")
old_names = pd.read_excel(MASTER, sheet_name="Old Names")

country_map = {}
for _, r in countries_df.iterrows():
    orig = str(r["original_name"]).strip()
    curr = str(r["current_name"]).strip()
    if orig and curr:
        country_map[orig.lower()] = curr

for _, r in old_names.iterrows():
    former = str(r["former"]).strip()
    current = str(r["current"]).strip()
    if former and current and former.lower() != current.lower():
        country_map[former.lower()] = current

def normalize_country(name):
    if pd.isna(name) or not name:
        return None
    n = str(name).strip()
    nl = n.lower()
    if nl in country_map:
        return country_map[nl]
    return n

# 2. Load matches

print("Loading All International Matches...")
matches = pd.read_excel(MASTER, sheet_name="All International Matches",
                        dtype={"home_score": float, "away_score": float})
matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
matches = matches.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"]).copy()
matches = matches.sort_values("date").reset_index(drop=True)

# Normalize team names
matches["home_team_norm"] = matches["home_team"].apply(normalize_country)
matches["away_team_norm"] = matches["away_team"].apply(normalize_country)
matches = matches.dropna(subset=["home_team_norm", "away_team_norm"])

print(f"  {len(matches)} matches loaded (from {matches['date'].min().date()} to {matches['date'].max().date()})")

# 3. Tournament Classification

print("Classifying tournaments...")
def classify_tournament(t):
    if pd.isna(t):
        return 0, 0, 0, 0
    t = str(t).lower().strip()
    is_wc = 1 if "world cup" in t and "qualifier" not in t else 0
    is_wcq = 1 if "world cup qualifier" in t or "world cup qualifying" in t else 0
    is_continental = 0
    for kw in ["european", "africa cup", "asian cup", "copa américa", "concacaf",
               "ofc", "euro", "afcon", "nations league", "nations cup",
               "championship", "qualifier"]:
        if kw in t:
            is_continental = 1
            break
    if "friendly" in t:
        is_friendly = 1
    else:
        is_friendly = 1 if not (is_wc or is_wcq or is_continental) else 0
    return is_wc, is_wcq, is_continental, is_friendly

tour_flags = matches["tournament"].apply(classify_tournament)
matches[["is_world_cup", "is_world_cup_qualifier", "is_continental", "is_friendly"]] = list(tour_flags)

# Target: 0=Away Win, 1=Draw, 2=Home Win
matches["target"] = np.where(matches["home_score"] > matches["away_score"], 2,
                  np.where(matches["home_score"] == matches["away_score"], 1, 0))

# 4. Compute ELO ratings from match history

print("Computing historical ELO ratings...")

INITIAL_ELO = 1500.0
K_FACTOR = 20.0

def expected_score(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

team_elo = {}
home_elos, away_elos = [], []
home_elo_pre, away_elo_pre = [], []

# First pass: compute pre-match ELOs
for _, m in matches.iterrows():
    ht = m["home_team_norm"]
    at = m["away_team_norm"]
    home_pre = team_elo.get(ht, INITIAL_ELO)
    away_pre = team_elo.get(at, INITIAL_ELO)
    home_elo_pre.append(home_pre)
    away_elo_pre.append(away_pre)
    
    expected_h = expected_score(home_pre, away_pre)
    expected_a = 1 - expected_h
    
    hs, aws = m["home_score"], m["away_score"]
    actual_h = 1.0 if hs > aws else (0.5 if hs == aws else 0.0)
    actual_a = 1.0 - actual_h
    
    new_home = home_pre + K_FACTOR * (actual_h - expected_h)
    new_away = away_pre + K_FACTOR * (actual_a - expected_a)
    
    team_elo[ht] = new_home
    team_elo[at] = new_away

matches["home_elo_pre"] = home_elo_pre
matches["away_elo_pre"] = away_elo_pre
matches["elo_diff"] = matches["home_elo_pre"] - matches["away_elo_pre"]

# Latest ELO for each team (for future predictions)
latest_elo = pd.DataFrame([
    {"team": team, "elo": elo} for team, elo in team_elo.items()
])

# 5. Load FIFA Rankings

print("Loading FIFA Rankings...")
fifa = pd.read_excel(FIFA, sheet_name="Rankings")
fifa["rank_date"] = pd.to_datetime(fifa["rank_date"])
fifa["country_norm"] = fifa["country_full"].apply(normalize_country)

# 6. Compute form features

print("Computing form features (last 5/10 matches)...")

def compute_form(matches_df):
    """For each row, compute form features from previous matches."""
    home_pts_5, away_pts_5 = [], []
    home_pts_10, away_pts_10 = [], []
    home_wr10, away_wr10 = [], []
    home_gf10, away_gf10 = [], []
    home_ga10, away_ga10 = [], []
    
    home_recent = {team: [] for team in matches_df["home_team_norm"].unique()}
    away_recent = {team: [] for team in matches_df["away_team_norm"].unique()}
    all_teams = set(list(matches_df["home_team_norm"].unique()) + list(matches_df["away_team_norm"].unique()))
    recent = {team: [] for team in all_teams}
    
    for _, m in matches_df.iterrows():
        ht, at = m["home_team_norm"], m["away_team_norm"]
        hs, aws = m["home_score"], m["away_score"]
        
        # Pre-match form from recent results
        rec_h = recent.get(ht, [])
        rec_a = recent.get(at, [])
        
        pts5_h = sum(r["pts"] for r in rec_h[-5:]) if rec_h else 0
        pts5_a = sum(r["pts"] for r in rec_a[-5:]) if rec_a else 0
        pts10_h = sum(r["pts"] for r in rec_h[-10:]) if rec_h else 0
        pts10_a = sum(r["pts"] for r in rec_a[-10:]) if rec_a else 0
        
        last10_h = rec_h[-10:] if len(rec_h) >= 10 else rec_h
        last10_a = rec_a[-10:] if len(rec_a) >= 10 else rec_a
        
        wr10_h = sum(r["pts"] == 3 for r in last10_h) / max(len(last10_h), 1)
        wr10_a = sum(r["pts"] == 3 for r in last10_a) / max(len(last10_a), 1)
        
        gf10_h = sum(r["gf"] for r in last10_h)
        gf10_a = sum(r["gf"] for r in last10_a)
        ga10_h = sum(r["ga"] for r in last10_h)
        ga10_a = sum(r["ga"] for r in last10_a)
        
        home_pts_5.append(pts5_h)
        away_pts_5.append(pts5_a)
        home_pts_10.append(pts10_h)
        away_pts_10.append(pts10_a)
        home_wr10.append(wr10_h)
        away_wr10.append(wr10_a)
        home_gf10.append(gf10_h)
        away_gf10.append(gf10_a)
        home_ga10.append(ga10_h)
        away_ga10.append(ga10_a)
        
        # Update recent results for both teams
        home_pts = 3 if hs > aws else (1 if hs == aws else 0)
        away_pts = 3 - home_pts if hs != aws else 1
        
        if ht not in recent:
            recent[ht] = []
        recent[ht].append({"pts": home_pts, "gf": hs, "ga": aws})
        
        if at not in recent:
            recent[at] = []
        recent[at].append({"pts": away_pts, "gf": aws, "ga": hs})
    
    matches_df["home_last5_pts"] = home_pts_5
    matches_df["away_last5_pts"] = away_pts_5
    matches_df["home_last10_pts"] = home_pts_10
    matches_df["away_last10_pts"] = away_pts_10
    matches_df["home_win_rate_last10"] = home_wr10
    matches_df["away_win_rate_last10"] = away_wr10
    matches_df["home_goals_scored_last10"] = home_gf10
    matches_df["away_goals_scored_last10"] = away_gf10
    matches_df["home_goals_conceded_last10"] = home_ga10
    matches_df["away_goals_conceded_last10"] = away_ga10
    
    return matches_df

matches = compute_form(matches)

# 7. Compute squad strength from player registry

print("Computing squad strength features...")

registry = pd.read_excel(REG)
registry["Country Norm"] = registry["Country"].apply(normalize_country)

# Map each tournament year: squad stats by country
def get_squad_stats(country, match_date):
    """Get aggregated squad market value for a country at a given date."""
    match_year = match_date.year
    # Find which WC year is closest but not after match_date
    avail_years = registry[registry["Country Norm"] == country]["Years"].dropna()
    if len(avail_years) == 0:
        return np.nan, np.nan, np.nan, np.nan
    
    # Get all years the player appeared in
    all_years = []
    for y_str in avail_years:
        for y in str(y_str).split(","):
            y = int(y.strip())
            if y <= match_year:
                all_years.append(y)
    
    if not all_years:
        return np.nan, np.nan, np.nan, np.nan
    
    latest_yr = max(all_years)
    
    # Get all players from this country for the latest available year
    squad = []
    for _, r in registry[registry["Country Norm"] == country].iterrows():
        years = str(r["Years"]).split(",")
        years_clean = [int(y.strip()) for y in years]
        if latest_yr in years_clean:
            mv = r.get("Market Value", np.nan)
            if pd.notna(mv) and mv > 0:
                squad.append(float(mv))
    
    if len(squad) < 2:
        return np.nan, np.nan, np.nan, np.nan
    
    squad_arr = np.array(squad)
    total = squad_arr.sum()
    avg = squad_arr.mean()
    med = np.median(squad_arr)
    top5 = np.sort(squad_arr)[-5:].sum()
    
    return total, avg, med, top5

# Vectorized approach: create year-based squad stats table
print("  Aggregating squad stats by country/year...")
squad_cache = {}
for country in matches["home_team_norm"].unique():
    for year in range(2000, 2027):
        squad_cache[(str(country), year)] = get_squad_stats(str(country), datetime(year, 6, 1))

def lookup_squad(team, date):
    result = squad_cache.get((str(team), date.year))
    if result is None:
        return np.nan, np.nan, np.nan, np.nan
    return result

sq_cols = matches.apply(
    lambda r: lookup_squad(r["home_team_norm"], r["date"]), axis=1, result_type="expand"
)
matches[["home_squad_mv", "home_avg_mv", "home_median_mv", "home_top5_mv"]] = sq_cols

sq_cols_a = matches.apply(
    lambda r: lookup_squad(r["away_team_norm"], r["date"]), axis=1, result_type="expand"
)
matches[["away_squad_mv", "away_avg_mv", "away_median_mv", "away_top5_mv"]] = sq_cols_a

# 8. Merge FIFA Rankings (nearest before match date)

print("Merging FIFA Rankings...")

def get_nearest_ranking(team, match_date, fifa_df):
    """Get the most recent FIFA ranking before match_date."""
    team_rankings = fifa_df[fifa_df["country_norm"] == team].copy()
    if len(team_rankings) == 0:
        return np.nan, np.nan
    team_rankings = team_rankings[team_rankings["rank_date"] <= match_date]
    if len(team_rankings) == 0:
        return np.nan, np.nan
    latest = team_rankings.sort_values("rank_date").iloc[-1]
    return latest["rank"], latest["total_points"]

fifa_cache = {}
def cached_fifa(team, date):
    key = (str(team), date)
    if key not in fifa_cache:
        fifa_cache[key] = get_nearest_ranking(str(team), date, fifa)
    return fifa_cache[key]

rank_cols = matches.apply(
    lambda r: cached_fifa(r["home_team_norm"], r["date"]), axis=1, result_type="expand"
)
matches[["home_fifa_rank", "home_fifa_points"]] = rank_cols

rank_cols_a = matches.apply(
    lambda r: cached_fifa(r["away_team_norm"], r["date"]), axis=1, result_type="expand"
)
matches[["away_fifa_rank", "away_fifa_points"]] = rank_cols_a

matches["rank_diff"] = matches["away_fifa_rank"] - matches["home_fifa_rank"]
matches["points_diff"] = matches["home_fifa_points"] - matches["away_fifa_points"]

# 9. Final dataset assembly

print("Assembling final dataset...")

feature_cols = [
    "home_elo_pre", "away_elo_pre", "elo_diff",
    "home_fifa_rank", "away_fifa_rank", "rank_diff",
    "home_fifa_points", "away_fifa_points", "points_diff",
    "home_last5_pts", "away_last5_pts",
    "home_last10_pts", "away_last10_pts",
    "home_win_rate_last10", "away_win_rate_last10",
    "home_goals_scored_last10", "away_goals_scored_last10",
    "home_goals_conceded_last10", "away_goals_conceded_last10",
    "home_squad_mv", "away_squad_mv",
    "home_avg_mv", "away_avg_mv",
    "home_median_mv", "away_median_mv",
    "home_top5_mv", "away_top5_mv",
    "is_world_cup", "is_world_cup_qualifier", "is_continental", "is_friendly",
    "target"
]

dataset = matches[feature_cols].copy()

# Drop rows with NaN in critical features
critical_cols = ["home_elo_pre", "away_elo_pre", "elo_diff"]
dataset = dataset.dropna(subset=critical_cols)

print(f"  Dataset shape: {dataset.shape}")
print(f"  Target distribution:\n  {dataset['target'].value_counts().sort_index().to_dict()}")

# Save
dataset.to_parquet(PARQUET, index=False)
print(f"\n  Saved to: {PARQUET}")

# Also save latest ELO for future predictions
latest_elo.to_csv(os.path.join(OUTPUT, "latest_team_elo.csv"), index=False)
print(f"  Latest ELO saved for {len(latest_elo)} teams")

print("\n" + "=" * 70)
print("PHASE 2 COMPLETE")
print("=" * 70)
