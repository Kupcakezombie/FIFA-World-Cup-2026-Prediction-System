"""Phase 4: Sanity tests - elite teams heavily favored vs weak teams"""
import pandas as pd
import numpy as np
import pickle
import json
import os, warnings
warnings.filterwarnings("ignore")

BASE = "File Path"
OUTPUT = os.path.join(BASE, "output")
MODELS_DIR = os.path.join(OUTPUT, "models")

# Load best model and artifacts
with open(os.path.join(MODELS_DIR, "catboost.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, "feature_names.json"), "r") as f:
    feature_cols = json.load(f)

print("=" * 70)
print("PHASE 4: SANITY TESTS")
print("=" * 70)

# Sanity matchups
matchups = [
    ("Brazil", "Cura\u00e7ao"),
    ("Argentina", "Canada"),
    ("France", "South Korea"),
    ("Spain", "New Zealand"),
    ("England", "Fiji"),
]

# Load latest ELO
latest_elo = pd.read_csv(os.path.join(OUTPUT, "latest_team_elo.csv"))
elo_dict = dict(zip(latest_elo["team"], latest_elo["elo"]))

# Load latest FIFA rankings
fifa = pd.read_excel(os.path.join(BASE, "FIFA Rankings.xlsx"), sheet_name="Rankings")
fifa["rank_date"] = pd.to_datetime(fifa["rank_date"])
latest_fifa = fifa[fifa["rank_date"] == fifa["rank_date"].max()]
fifa_rank_dict = dict(zip(latest_fifa["country_full"], latest_fifa["rank"]))
fifa_points_dict = dict(zip(latest_fifa["country_full"], latest_fifa["total_points"]))

# Load registry for squad values (latest year)
reg = pd.read_excel(os.path.join(OUTPUT, "WorldCup_Player_Registry.xlsx"))

def get_squad_val(country):
    """Get latest squad total market value for a country."""
    squad = []
    for _, r in reg[reg["Country"] == country].iterrows():
        mv = r.get("Market Value", np.nan)
        if pd.notna(mv) and mv > 0:
            squad.append(float(mv))
    if len(squad) < 2:
        return 0, 0, 0, 0
    squad_arr = np.array(squad)
    return squad_arr.sum(), squad_arr.mean(), np.median(squad_arr), np.sort(squad_arr)[-5:].sum()

print(f"\n{'Home':20s} {'Away':20s} {'Home Win%':10s} {'Draw%':10s} {'Away Win%':10s}  {'Expected'}")
print("-" * 80)

for home, away in matchups:
    # ELO
    home_elo = elo_dict.get(home, 1500.0)
    away_elo = elo_dict.get(away, 1500.0)
    
    # FIFA
    home_rank = float(fifa_rank_dict.get(home, np.nan))
    away_rank = float(fifa_rank_dict.get(away, np.nan))
    home_pts = float(fifa_points_dict.get(home, np.nan))
    away_pts = float(fifa_points_dict.get(away, np.nan))
    
    rank_diff = away_rank - home_rank if not (np.isnan(home_rank) or np.isnan(away_rank)) else 0
    pts_diff = home_pts - away_pts if not (np.isnan(home_pts) or np.isnan(away_pts)) else 0
    
    home_fifa_rank = home_rank if not np.isnan(home_rank) else 200
    away_fifa_rank = away_rank if not np.isnan(away_rank) else 200
    home_fifa_pts = home_pts if not np.isnan(home_pts) else 0
    away_fifa_pts = away_pts if not np.isnan(away_pts) else 0
    
    # Squad
    h_tot, h_avg, h_med, h_top5 = get_squad_val(home)
    a_tot, a_avg, a_med, a_top5 = get_squad_val(away)
    
    # Build feature vector
    features = {
        "home_elo_pre": home_elo,
        "away_elo_pre": away_elo,
        "elo_diff": home_elo - away_elo,
        "home_fifa_rank": home_fifa_rank,
        "away_fifa_rank": away_fifa_rank,
        "rank_diff": rank_diff,
        "home_fifa_points": home_fifa_pts,
        "away_fifa_points": away_fifa_pts,
        "points_diff": pts_diff,
        "home_last5_pts": 10, "away_last5_pts": 2,
        "home_last10_pts": 22, "away_last10_pts": 5,
        "home_win_rate_last10": 0.6, "away_win_rate_last10": 0.2,
        "home_goals_scored_last10": 18, "away_goals_scored_last10": 6,
        "home_goals_conceded_last10": 5, "away_goals_conceded_last10": 15,
        "home_squad_mv": h_tot, "away_squad_mv": a_tot,
        "home_avg_mv": h_avg, "away_avg_mv": a_avg,
        "home_median_mv": h_med, "away_median_mv": a_med,
        "home_top5_mv": h_top5, "away_top5_mv": a_top5,
        "is_world_cup": 0, "is_world_cup_qualifier": 0,
        "is_continental": 0, "is_friendly": 1,
    }
    
    X = pd.DataFrame([features])[feature_cols]
    X = X.fillna(0)
    
    probs = model.predict_proba(X)[0]
    home_win_pct = probs[2] * 100
    draw_pct = probs[1] * 100
    away_win_pct = probs[0] * 100
    
    expected = "OK" if home_elo - away_elo > 200 and home_win_pct > 60 else "CHECK"
    print(f"{home:20s} {away:20s} {home_win_pct:>7.1f}%  {draw_pct:>7.1f}%  {away_win_pct:>7.1f}%  [{expected}]  (Elo: {int(home_elo)} vs {int(away_elo)})")

print("\n" + "=" * 70)
print("PHASE 4 COMPLETE")
print("=" * 70)
