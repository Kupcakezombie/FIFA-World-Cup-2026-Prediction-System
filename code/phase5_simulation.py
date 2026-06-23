"""
Phase 5: World Cup 2026 Simulation (10000 runs, optimized)
Pre-computes all match probabilities for speed.
"""
import pandas as pd
import numpy as np
import pickle, json, warnings, os
warnings.filterwarnings("ignore")

BASE = "File Path"
OUTPUT = os.path.join(BASE, "output")
MODELS_DIR = os.path.join(OUTPUT, "models")
MASTER = os.path.join(BASE, "Master Data.xlsx")
N_SIMULATIONS = 10000
np.random.seed(42)

print("=" * 70)
print("PHASE 5: WORLD CUP 2026 SIMULATION")
print("=" * 70)

print("\n1. Loading model and tournament data...")
with open(os.path.join(MODELS_DIR, "catboost.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, "feature_names.json"), "r") as f:
    feature_cols = json.load(f)

groups_df = pd.read_excel(MASTER, sheet_name="2026 World Cup Groups")
groups = {}
for _, r in groups_df.iterrows():
    letter = r["group_letter"]
    if letter not in groups:
        groups[letter] = []
    groups[letter].append(r["team_name"])

print(f"   Groups: {list(groups.keys())}")

# Load team strengths
latest_elo = pd.read_csv(os.path.join(OUTPUT, "latest_team_elo.csv"))
elo_dict = dict(zip(latest_elo["team"], latest_elo["elo"]))
fifa = pd.read_excel(os.path.join(BASE, "FIFA Rankings.xlsx"), sheet_name="Rankings")
fifa["rank_date"] = pd.to_datetime(fifa["rank_date"])
latest_fifa = fifa[fifa["rank_date"] == fifa["rank_date"].max()]
fifa_rank_dict = dict(zip(latest_fifa["country_full"], latest_fifa["rank"]))
fifa_points_dict = dict(zip(latest_fifa["country_full"], latest_fifa["total_points"]))
reg = pd.read_excel(os.path.join(OUTPUT, "WorldCup_Player_Registry.xlsx"))

def get_squad_val(country):
    squad = []
    for _, r in reg[reg["Country"] == country].iterrows():
        mv = r.get("Market Value", np.nan)
        if pd.notna(mv) and mv > 0:
            squad.append(float(mv))
    if len(squad) < 2:
        return 0, 0, 0, 0
    s = np.array(squad)
    return s.sum(), s.mean(), np.median(s), np.sort(s)[-5:].sum()

# Load actual team form data
team_form = pd.read_csv(os.path.join(OUTPUT, "team_form.csv"))
form_dict = {}
for _, r in team_form.iterrows():
    form_dict[r["team"]] = (r["last5_pts"], r["last10_pts"],
                            r["win_rate_last10"], r["goals_scored_last10"],
                            r["goals_conceded_last10"])

# Build feature vectors for all teams
team_feats = {}
all_teams = set()
for g, teams in groups.items():
    for t in teams:
        all_teams.add(t)
        elo = elo_dict.get(t, 1500.0)
        rank = float(fifa_rank_dict.get(t, 200))
        pts = float(fifa_points_dict.get(t, 0))
        s_tot, s_avg, s_med, s_top5 = get_squad_val(t)
        fd = form_dict.get(t, (6, 14, 0.4, 12, 14))
        team_feats[t] = (elo, rank, pts, s_tot, s_avg, s_med, s_top5) + fd

# Pre-compute ALL possible match probabilities
print("\n2. Pre-computing all match probabilities...")
match_probs = {}
team_list = sorted(all_teams)
n = len(team_list)
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        h = team_list[i]
        a = team_list[j]
        hf = team_feats[h]
        af = team_feats[a]
        features = {
            "home_elo_pre": hf[0], "away_elo_pre": af[0], "elo_diff": hf[0] - af[0],
            "home_fifa_rank": hf[1], "away_fifa_rank": af[1], "rank_diff": af[1] - hf[1],
            "home_fifa_points": hf[2], "away_fifa_points": af[2], "points_diff": hf[2] - af[2],
            "home_last5_pts": hf[7], "away_last5_pts": af[7],
            "home_last10_pts": hf[8], "away_last10_pts": af[8],
            "home_win_rate_last10": hf[9], "away_win_rate_last10": af[9],
            "home_goals_scored_last10": hf[10], "away_goals_scored_last10": af[10],
            "home_goals_conceded_last10": hf[11], "away_goals_conceded_last10": af[11],
            "home_squad_mv": hf[3], "away_squad_mv": af[3],
            "home_avg_mv": hf[4], "away_avg_mv": af[4],
            "home_median_mv": hf[5], "away_median_mv": af[5],
            "home_top5_mv": hf[6], "away_top5_mv": af[6],
            "is_world_cup": 1, "is_world_cup_qualifier": 0,
            "is_continental": 0, "is_friendly": 0,
        }
        X = pd.DataFrame([features])[feature_cols].fillna(0)
        probs = model.predict_proba(X)[0]
        match_probs[(h, a)] = probs
print(f"   Cached {len(match_probs)} matchups")

def predict(h, a):
    return match_probs.get((h, a), np.array([0.3, 0.25, 0.45]))

def simulate_match(probs):
    r = np.random.random()
    if r < probs[2]:
        return 3, 0
    elif r < probs[2] + probs[1]:
        return 1, 1
    else:
        return 0, 3

def estimate_goals(h_elo, a_elo, hp, ap):
    expected_h = max(0.3, min(3.0, 0.5 + 0.3 * (h_elo - a_elo) / 400))
    expected_a = max(0.3, min(3.0, 0.5 + 0.3 * (a_elo - h_elo) / 400))
    hg = int(np.random.poisson(expected_h))
    ag = int(np.random.poisson(expected_a))
    if hp == 3 and hg <= ag:
        hg = ag + max(1, int(np.random.exponential(1)))
    elif ap == 3 and ag <= hg:
        ag = hg + max(1, int(np.random.exponential(1)))
    elif hp == ap == 1 and hg != ag:
        hg = ag = max(hg, ag)
    return hg, ag

# Group stage match schedule
group_matches_map = {}
for g_letter in groups.keys():
    # Generate all 6 matches for this group
    team_names = groups[g_letter]
    group_matches_map[g_letter] = [
        (team_names[0], team_names[1]),
        (team_names[2], team_names[3]),
        (team_names[0], team_names[2]),
        (team_names[1], team_names[3]),
        (team_names[0], team_names[3]),
        (team_names[1], team_names[2]),
    ]

print(f"\n3. Running {N_SIMULATIONS} simulations...")

# Round of 32 bracket definition (using slot notation)
r32_bracket = [
    ("2A", "2B"), ("1C", "2F"), ("1E", "3A"), ("1F", "2C"),
    ("2E", "2I"), ("1I", "3C"), ("1A", "3E"), ("1L", "3E"),
    ("1G", "3A"), ("1D", "3B"), ("1H", "2J"), ("2K", "2L"),
    ("1B", "3E"), ("2D", "2G"), ("1J", "2H"), ("1K", "3D"),
]

all_ko_data = []
champion_count = {}
advance_count = {g: {t: {"gs": 0, "r32": 0, "r16": 0, "qf": 0, "sf": 0, "final": 0, "champ": 0} for t in teams} for g, teams in groups.items()}
group_pts_total = {g: {t: {"pts": 0, "gd": 0, "gf": 0, "w": 0, "d": 0} for t in teams} for g, teams in groups.items()}

for sim in range(N_SIMULATIONS):
    if (sim + 1) % 1000 == 0:
        print(f"   {sim+1}/{N_SIMULATIONS}")
    
    # Simulate all groups
    group_standings = {}
    for g_letter, teams in groups.items():
        standings = {t: {"pts": 0, "gd": 0, "gf": 0, "ga": 0} for t in teams}
        for home, away in group_matches_map[g_letter]:
            probs = predict(home, away)
            hp, ap = simulate_match(probs)
            h_elo = team_feats[home][0]
            a_elo = team_feats[away][0]
            hg, ag = estimate_goals(h_elo, a_elo, hp, ap)
            standings[home]["pts"] += hp
            standings[home]["gf"] += hg
            standings[home]["ga"] += ag
            standings[home]["gd"] += hg - ag
            standings[away]["pts"] += ap
            standings[away]["gf"] += ag
            standings[away]["ga"] += hg
            standings[away]["gd"] += ag - hg
        
        sorted_standings = sorted(standings.items(), key=lambda x: (x[1]["pts"], x[1]["gd"], x[1]["gf"]), reverse=True)
        group_standings[g_letter] = sorted_standings
    
    # Extract results
    gw = {}  # group winners {letter: name}
    gr = {}  # group runners-up
    gt = {}  # group third-placed
    for g_letter, standing in sorted(group_standings.items()):
        gw[g_letter] = standing[0][0]
        gr[g_letter] = standing[1][0]
        gt[g_letter] = (standing[2][0], standing[2][1]["pts"], standing[2][1]["gd"], standing[2][1]["gf"])
        # Track group stage pts
        for rank, (team, s) in enumerate(standing):
            gp = group_pts_total[g_letter][team]
            gp["pts"] += s["pts"]
            gp["gd"] += s["gd"]
            gp["gf"] += s["gf"]
            if rank == 0: gp["w"] += 1
            elif rank == 1: gp["d"] += 1
    
    # Best 8 third-placed teams
    thirds = [(g, t[0], t[1], t[2], t[3]) for g, t in gt.items()]
    thirds.sort(key=lambda x: (x[2], x[3], x[4]), reverse=True)
    best_third = {t[0]: t[1] for t in thirds[:8]}
    
    def resolve(slot):
        g = slot[1]
        if slot[0] == "1":
            return gw[g]
        elif slot[0] == "2":
            return gr[g]
        elif slot[0] == "3":
            return best_third.get(g, gt[g][0])
        return slot
    
    def ko_round(matchups):
        winners = []
        for h_slot, a_slot in matchups:
            h = resolve(h_slot)
            a = resolve(a_slot)
            probs = predict(h, a)
            r = np.random.random()
            if r < probs[2]:
                winners.append(h)
            elif r < probs[2] + probs[1]:
                winners.append(h if np.random.random() > 0.5 else a)
            else:
                winners.append(a)
        return winners
    
    r32_w = ko_round(r32_bracket)
    
    r16_bracket = [(r32_w[0], r32_w[2]), (r32_w[1], r32_w[4]),
                   (r32_w[3], r32_w[5]), (r32_w[6], r32_w[7]),
                   (r32_w[10], r32_w[11]), (r32_w[8], r32_w[9]),
                   (r32_w[13], r32_w[15]), (r32_w[12], r32_w[14])]
    r16_w = ko_round(r16_bracket)
    
    qf_bracket = [(r16_w[0], r16_w[1]), (r16_w[2], r16_w[3]),
                  (r16_w[4], r16_w[5]), (r16_w[6], r16_w[7])]
    qf_w = ko_round(qf_bracket)
    
    sf_bracket = [(qf_w[0], qf_w[1]), (qf_w[2], qf_w[3])]
    sf_w = ko_round(sf_bracket)
    
    probs = predict(sf_w[0], sf_w[1])
    r = np.random.random()
    if r < probs[2]:
        champ, runner_up = sf_w[0], sf_w[1]
    elif r > probs[2] + probs[1]:
        champ, runner_up = sf_w[1], sf_w[0]
    else:
        if np.random.random() > 0.5:
            champ, runner_up = sf_w[0], sf_w[1]
        else:
            champ, runner_up = sf_w[1], sf_w[0]
    
    champion_count[champ] = champion_count.get(champ, 0) + 1
    all_ko_data.append({"sim": sim + 1, "champion": champ})
    
    for g_letter in groups.keys():
        for team in groups[g_letter]:
            ac = advance_count[g_letter][team]
            if team in r32_w: ac["r32"] += 1
            if team in r16_w: ac["r16"] += 1
            if team in qf_w: ac["qf"] += 1
            if team in sf_w: ac["sf"] += 1
            if team == champ: ac["final"] += 1; ac["champ"] += 1
            elif team == runner_up: ac["final"] += 1

print(f"\n4. Generating output files...")

# Group predictions
grp_rows = []
for g_letter in sorted(groups.keys()):
    for team in groups[g_letter]:
        gp = group_pts_total[g_letter][team]
        ac = advance_count[g_letter][team]
        grp_rows.append({
            "Group": g_letter, "Team": team,
            "Avg Points": gp["pts"] / N_SIMULATIONS,
            "Avg GD": gp["gd"] / N_SIMULATIONS, "Avg GF": gp["gf"] / N_SIMULATIONS,
            "Group Win %": gp["w"] / N_SIMULATIONS * 100,
            "Top 2 %": (gp["w"] + gp["d"]) / N_SIMULATIONS * 100,
            "R32 %": ac["r32"] / N_SIMULATIONS * 100,
            "R16 %": ac["r16"] / N_SIMULATIONS * 100,
            "QF %": ac["qf"] / N_SIMULATIONS * 100,
            "SF %": ac["sf"] / N_SIMULATIONS * 100,
            "Final %": ac["final"] / N_SIMULATIONS * 100,
            "Champion %": ac["champ"] / N_SIMULATIONS * 100,
        })
pd.DataFrame(grp_rows).to_excel(os.path.join(OUTPUT, "group_predictions.xlsx"), index=False)
print(f"   group_predictions.xlsx")

# Champion probabilities
champ_rows = sorted(champion_count.items(), key=lambda x: x[1], reverse=True)
champ_df = pd.DataFrame(champ_rows, columns=["Team", "Simulations Won"])
champ_df["Probability %"] = champ_df["Simulations Won"] / N_SIMULATIONS * 100
champ_df.to_excel(os.path.join(OUTPUT, "champion_probabilities.xlsx"), index=False)
print(f"   champion_probabilities.xlsx")

# Advancement probabilities
adv_rows = []
for g_letter in sorted(groups.keys()):
    for team in groups[g_letter]:
        ac = advance_count[g_letter][team]
        adv_rows.append({
            "Group": g_letter, "Team": team,
            "Group Stage %": 100,
            "Round of 32 %": ac["r32"] / N_SIMULATIONS * 100,
            "Round of 16 %": ac["r16"] / N_SIMULATIONS * 100,
            "Quarterfinal %": ac["qf"] / N_SIMULATIONS * 100,
            "Semifinal %": ac["sf"] / N_SIMULATIONS * 100,
            "Final %": ac["final"] / N_SIMULATIONS * 100,
            "Champion %": ac["champ"] / N_SIMULATIONS * 100,
        })
pd.DataFrame(adv_rows).to_excel(os.path.join(OUTPUT, "advancement_probabilities.xlsx"), index=False)
print(f"   advancement_probabilities.xlsx")

# Knockout predictions
pd.DataFrame(all_ko_data).to_excel(os.path.join(OUTPUT, "knockout_predictions.xlsx"), index=False)
print(f"   knockout_predictions.xlsx")

print(f"\n5. Top 20 Champions:")
for i, (team, wins) in enumerate(champ_rows[:20]):
    print(f"   {i+1:2d}. {team:25s} {wins:6d} ({wins/N_SIMULATIONS*100:5.2f}%)")

print("\n" + "=" * 70)
print("PHASE 5 COMPLETE")
print("=" * 70)
