"""
World Cup Player Registry Builder
==================================
Creates a registry of all World Cup squad players from 2014, 2018, 2022, and 2026.
Enriches with TransferMarket and StatsBomb data.
Matching rule: DOB + Country + Player Name must all agree for a merge.
"""

import os
import re
import csv
import datetime
import difflib
from collections import defaultdict, OrderedDict

import openpyxl

# Paths
BASE    = r"File Path"
CODE    = os.path.join(BASE, "code")
OUTPUT  = os.path.join(BASE, "output")

TXT_2014 = os.path.join(BASE, "2014.txt")
TXT_2018 = os.path.join(BASE, "2018.txt")
TXT_2022 = os.path.join(BASE, "2022.txt")

MASTER_DATA  = os.path.join(BASE, "Master Data.xlsx")
TRANSFER_MKT = os.path.join(BASE, "Transfer Market DataSet.xlsx")
STATSBOMB_CSV = os.path.join(BASE, "StatsBomb_CSV")

OUT_REGISTRY = os.path.join(OUTPUT, "WorldCup_Player_Registry.xlsx")
OUT_ALIASES  = os.path.join(OUTPUT, "Player_Alias_Report.xlsx")
OUT_AUDIT    = os.path.join(OUTPUT, "Registry_Audit.xlsx")
OUT_UNMATCHED = os.path.join(OUTPUT, "Unmatched_Players.xlsx")
OUT_REPORT   = os.path.join(OUTPUT, "Build_Report.txt")

NAME_SIMILARITY_THRESHOLD = 0.80

report_lines = []  # Global accumulator for build report

def report(msg):
    """Print and accumulate report lines."""
    print(msg)
    report_lines.append(msg)

# Helpers

def normalize_dob(dob_str):
    """Convert various DOB strings to YYYY-MM-DD."""
    if not dob_str:
        return None
    dob_str = str(dob_str).strip()
    # Remove time component if present
    dob_str = dob_str.split()[0] if ' ' in dob_str and '-' in dob_str else dob_str

    # Already YYYY-MM-DD
    m = re.match(r'^(\d{4})-(\d{1,2})-(\d{1,2})$', dob_str)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"

    # DD-MM-YYYY
    m = re.match(r'^(\d{1,2})-(\d{1,2})-(\d{4})$', dob_str)
    if m:
        return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"

    # DD/MM/YYYY
    m = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{4})$', dob_str)
    if m:
        return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"

    # "2 January 1983" or "2 January 1983 (31)" or "8 Apr 1992 (22)"
    # Also "15 January 1973 (aged 45)"
    dob_str_clean = re.sub(r'\([^)]*\)', '', dob_str).strip()
    # Remove "aged" prefix
    dob_str_clean = re.sub(r'\baged\b', '', dob_str_clean).strip()
    for fmt in ('%d %B %Y', '%d %b %Y', '%B %d %Y', '%b %d %Y'):
        try:
            dt = datetime.datetime.strptime(dob_str_clean, fmt)
            return dt.strftime('%Y-%m-%d')
        except ValueError:
            continue

    return None


def normalize_country(name):
    """Standardize country names."""
    mapping = {
        'USA': 'United States',
        'U.S.A.': 'United States',
        'United States of America': 'United States',
        'England': 'England',
        'South Korea': 'South Korea',
        'Korea Republic': 'South Korea',
        'Korea': 'South Korea',
        'Iran': 'Iran',
        'Ivory Coast': "Côte d'Ivoire",
        'Cote d\'Ivoire': "Côte d'Ivoire",
        'DR Congo': 'DR Congo',
        'D.R. Congo': 'DR Congo',
        'Democratic Republic of the Congo': 'DR Congo',
    }
    name = name.strip()
    if name.upper() == name and len(name) > 2:
        name = name.title()
    return mapping.get(name, name)


def clean_player_name(name):
    """Remove captain/leadership suffixes like '(captain)', '(c)' etc."""
    if not name:
        return ''
    name = re.sub(r'\(captain\)', '', name, flags=re.IGNORECASE).strip()
    name = re.sub(r'\(c\)', '', name, flags=re.IGNORECASE).strip()
    return name.strip()


def name_similarity(a, b):
    a = a.lower().strip()
    b = b.lower().strip()
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def parse_dob_age_cell(cell_text):
    """Extract DOB from a cell that may contain age info."""
    if not cell_text:
        return None
    cell_text = str(cell_text).strip()
    cell_text = re.sub(r'\s*\([^)]*\)\s*', '', cell_text)
    cell_text = re.sub(r'\baged\s*\d+\b', '', cell_text).strip()
    return normalize_dob(cell_text)


# Phase A1: Parse TXT Files

def parse_txt_file(filepath, year):
    """
    Parse a Wikipedia-styled World Cup squad text file.
    Returns list of dicts: {name, country, year, position, dob, club, caps, goals}
    """
    players = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    current_country = None
    header_mode = None  # which column layout we're in

    # Define known header patterns
    # Pattern 1: No. Pos. Player DOB Height Club Caps Goals (2014 common, 2018, 2022)
    # Pattern 2: No. Player Position DOB Height Club Caps Goals (2014 Mexico style)
    # Pattern 3: No. Position Player DOB Height Club Caps Goals (2014 Cameroon style)

    for i, raw_line in enumerate(lines):
        line = raw_line.rstrip('\n\r')

        # Detect country name: lines that are just a country name (not tab-separated, not "Group", not "Coach", not empty)
        stripped = line.strip()
        if stripped and '\t' not in line and not stripped.startswith('Group') and not stripped.startswith('Coach'):
            # Check if this looks like a country name (no tab, not a date, not too long)
            # Skip known non-country lines
            skip_words = ['Article', 'Talk', 'Read', 'Edit', 'View', 'Tools', 'Appearance', 'Text',
                          'Small', 'Standard', 'Wide', 'Color', 'Automatic', 'Light', 'Dark', 'From',
                          'The', 'A', 'The squad', 'The full', 'This', 'No.', 'Group A', 'Group B',
                          'Group C', 'Group D', 'Group E', 'Group F', 'Group G', 'Group H']
            if stripped in skip_words:
                continue
            # Skip narrative paragraph starts
            if len(stripped) > 40:
                continue
            # Skip lines with numbers or common words
            if re.match(r'^[A-Z][a-z]+(\s[A-Z][a-z]+)*$', stripped) and len(stripped) > 2:
                # Check this is actually a new country section
                # Look for "No." header or coach line or squad text nearby
                is_country = False
                for j in range(i+1, min(i+5, len(lines))):
                    nxt = lines[j].strip()
                    if nxt.startswith('Coach') or nxt.startswith('No.') and '\t' in lines[j]:
                        is_country = True
                        break
                if is_country:
                    current_country = stripped

        # Detect header rows
        if '\t' in line:
            parts = line.split('\t')
            parts_stripped = [p.strip() for p in parts]

            # Check if this is a table header
            header_key = ' '.join(parts_stripped)

            if 'No.' in parts_stripped[0] if parts_stripped else False:
                # Determine header layout
                pos_options = ['Pos.', 'Position', 'Pos']
                player_options = ['Player']
                dob_options = ['Date of Birth (Age)', 'DOB (Age)', 'Date of birth (age)', 'Date of Birth (Age)', 'DOB']

                col_map = {}
                for idx, p in enumerate(parts_stripped):
                    if p in pos_options or p == 'Pos.' or p.startswith('Pos'):
                        col_map['pos'] = idx
                    elif p in ('Player',):
                        col_map['player'] = idx
                    elif any(d in p for d in ['Date of Birth', 'Date of birth', 'DOB']):
                        col_map['dob'] = idx
                    elif p in ('Height', 'Height (cm)'):
                        col_map['height'] = idx
                    elif p in ('Club',):
                        col_map['club'] = idx
                    elif p in ('Caps',):
                        col_map['caps'] = idx
                    elif p in ('Goals',):
                        col_map['goals'] = idx
                    elif p == 'Caps/Goals':
                        col_map['caps_goals'] = idx

                if col_map:
                    header_mode = col_map
                    continue  # Don't process header as data

            # If we have a header mode and a country, check if this is a data row
            if header_mode and current_country and parts_stripped:
                # Data rows start with a number (jersey number)
                first = parts_stripped[0]
                if re.match(r'^\d+$', first) and len(parts) >= 5:
                    try:
                        player = parse_player_row(parts_stripped, header_mode, current_country, year)
                        if player and player.get('name') and player.get('dob'):
                            players.append(player)
                    except Exception:
                        continue

    return players


def parse_player_row(parts, col_map, country, year):
    """Parse a player row based on detected column layout."""
    player = {
        'name': '',
        'country': country,
        'year': year,
        'position': '',
        'dob': '',
        'club': '',
        'caps': 0,
        'goals': 0,
        'source_raw_name': '',
    }

    # Player name
    if 'player' in col_map and col_map['player'] < len(parts):
        name = parts[col_map['player']]
        player['source_raw_name'] = name
        player['name'] = clean_player_name(name)

    # Position
    if 'pos' in col_map and col_map['pos'] < len(parts):
        player['position'] = parts[col_map['pos']]

    # DOB - extract from the cell
    if 'dob' in col_map and col_map['dob'] < len(parts):
        dob_raw = parts[col_map['dob']]
        player['dob'] = parse_dob_age_cell(dob_raw)

    # Club
    if 'club' in col_map and col_map['club'] < len(parts):
        player['club'] = parts[col_map['club']]

    # Caps & Goals (either separate or combined)
    if 'caps' in col_map and col_map['caps'] < len(parts):
        try:
            player['caps'] = int(parts[col_map['caps']])
        except ValueError:
            pass
    if 'goals' in col_map and col_map['goals'] < len(parts):
        try:
            player['goals'] = int(parts[col_map['goals']])
        except ValueError:
            pass
    if 'caps_goals' in col_map and col_map['caps_goals'] < len(parts):
        cg = parts[col_map['caps_goals']]
        m = re.match(r'(\d+)/(\d+)', cg)
        if m:
            player['caps'] = int(m.group(1))
            player['goals'] = int(m.group(2))

    return player


# Phase A2: Parse 2026 Squad from Master Data

def parse_2026_squad():
    """Parse World Cup 2026 Player List from Master Data.xlsx."""
    wb = openpyxl.load_workbook(MASTER_DATA, read_only=True, data_only=True)
    ws = wb['World Cup 2026 Player List']

    players = []
    headers = None
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            headers = [str(h).strip() if h else '' for h in row]
            continue
        if not row or not row[3]:
            continue

        # Index mapping: Group Table=0, Nation=1, Position=2, Player Name=3,
        # First Name(s)=4, Last Name(s)=5, Name On Shirt=6, DOB=7,
        # Club=8, Height (CM)=9, Caps=10, Goals=11
        nation = str(row[1]).strip() if row[1] else ''
        position = str(row[2]).strip() if row[2] else ''
        player_name = str(row[3]).strip() if row[3] else ''
        first_name = str(row[4]).strip() if row[4] else ''
        last_name = str(row[5]).strip() if row[5] else ''
        name_shirt = str(row[6]).strip() if row[6] else ''
        dob_raw = row[7]
        club = str(row[8]).strip() if row[8] else ''
        height = row[9]
        caps = row[10]
        goals = row[11]

        # Convert caps/goals to int
        caps_int = None
        if caps is not None:
            try:
                caps_int = int(caps)
            except (ValueError, TypeError):
                caps_int = 0
        goals_int = None
        if goals is not None:
            try:
                goals_int = int(goals)
            except (ValueError, TypeError):
                goals_int = 0

        dob = normalize_dob(str(dob_raw)) if dob_raw else None
        if not dob:
            continue

        # Use "Player Name" column (which is formatted like "RANGEL Raul") as primary
        display_name = player_name

        players.append({
            'name': display_name,
            'first_name': first_name,
            'last_name': last_name,
            'name_shirt': name_shirt,
            'country': nation,
            'year': 2026,
            'position': position,
            'dob': dob,
            'club': club,
            'height': height,
            'caps': caps_int,
            'goals': goals_int,
        })

    wb.close()
    return players


# Phase B: Build Registry with Triple-Constraint Matching

def build_registry(all_players_by_year):
    """
    Build a deduplicated registry.
    Matching rule: DOB + Country + Player Name (fuzzy) must ALL agree.
    """
    registry = []  # list of player dicts with merged info
    aliases = []   # list of {player_id, source, name_variant}
    audit_log = []  # list of merge/creation decisions

    next_id = 1

    years = sorted(all_players_by_year.keys())

    for year in years:
        for player in all_players_by_year[year]:
            matched = None
            best_sim = 0

            for existing in registry:
                # Rule 1: DOB must match
                if existing['dob'] != player['dob']:
                    continue

                # Rule 2: Country must match
                if normalize_country(existing['country']) != normalize_country(player['country']):
                    continue

                # Rule 3: Name must be similar enough
                sim = name_similarity(existing['name'], player['name'])
                if sim >= NAME_SIMILARITY_THRESHOLD and sim > best_sim:
                    best_sim = sim
                    matched = existing

            if matched:
                # Merge
                if year not in matched['years']:
                    matched['years'].append(year)
                # Update caps/goals for specific year
                if player.get('caps') is not None:
                    matched[f'caps_{year}'] = player['caps']
                    # Use latest year's caps as the "total" (career caps at most recent tournament)
                    if year > matched.get('_latest_year', 0):
                        matched['total_caps'] = player['caps']
                        matched['_latest_year'] = year
                if player.get('goals') is not None:
                    matched[f'goals_{year}'] = player['goals']
                    if year > matched.get('_latest_year', 0):
                        matched['total_goals'] = player['goals']
                # Keep club from most recent year
                if player.get('club'):
                    matched['club'] = player['club']
                if player.get('position') and not matched.get('position'):
                    matched['position'] = player['position']

                # Record alias
                if player['name'] != matched['name']:
                    aliases.append({
                        'player_id': matched['player_id'],
                        'registry_name': matched['name'],
                        'alias': player['name'],
                        'source': f'{year} Squad',
                    })

                audit_log.append({
                    'action': 'MERGED',
                    'player_id': matched['player_id'],
                    'name': matched['name'],
                    'country': matched['country'],
                    'dob': matched['dob'],
                    'from_year': year,
                    'name_in_source': player['name'],
                })
            else:
                # Create new entry
                entry = {
                    'player_id': next_id,
                    'name': player['name'],
                    'country': player['country'],
                    'country_normalized': normalize_country(player['country']),
                    'dob': player['dob'],
                    'position': player.get('position', ''),
                    'club': player.get('club', ''),
                    'height': player.get('height', ''),
                    'years': [year],
                    '_latest_year': year,
                    'total_caps': player.get('caps') or 0,
                    'total_goals': player.get('goals') or 0,
                    'market_value': None,
                    'highest_market_value': None,
                    'tm_position': None,
                    'tm_club': None,
                    'statsbomb_goals': 0,
                    'statsbomb_assists': 0,
                    'statsbomb_minutes': 0,
                    'statsbomb_xg': 0.0,
                    'statsbomb_appearances': 0,
                }
                for y in [2014, 2018, 2022, 2026]:
                    entry[f'caps_{y}'] = player.get('caps') if year == y else None
                    entry[f'goals_{y}'] = player.get('goals') if year == y else None

                registry.append(entry)

                audit_log.append({
                    'action': 'CREATED',
                    'player_id': next_id,
                    'name': entry['name'],
                    'country': entry['country'],
                    'dob': entry['dob'],
                    'from_year': year,
                    'name_in_source': player['name'],
                })

                next_id += 1

    return registry, aliases, audit_log


# Phase C1: Enrich from TransferMarket

def load_transfermarket_players():
    """Load Transfer Market historical players for enrichment."""
    wb = openpyxl.load_workbook(TRANSFER_MKT, read_only=True, data_only=True)
    ws = wb['Historical players_fixed']

    players = []
    headers = [str(h).strip() if h else '' for h in next(ws.iter_rows(max_row=1, values_only=True))]

    # Map relevant columns
    idx_name = headers.index('name') if 'name' in headers else None
    idx_dob = headers.index('date_of_birth') if 'date_of_birth' in headers else None
    idx_country = headers.index('country_of_citizenship') if 'country_of_citizenship' in headers else None
    idx_position = headers.index('position') if 'position' in headers else None
    idx_sub_pos = headers.index('sub_position') if 'sub_position' in headers else None
    idx_mv = headers.index('market_value_in_eur') if 'market_value_in_eur' in headers else None
    idx_hmv = headers.index('highest_market_value_in_eur') if 'highest_market_value_in_eur' in headers else None
    idx_club = headers.index('current_club_name') if 'current_club_name' in headers else None

    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or not row[0]:
            continue
        p = {}
        if idx_name is not None:
            p['name'] = str(row[idx_name]).strip() if row[idx_name] else ''
        if idx_dob is not None:
            p['dob'] = normalize_dob(str(row[idx_dob])) if row[idx_dob] else None
        if idx_country is not None:
            p['country'] = str(row[idx_country]).strip() if row[idx_country] else ''
        if idx_position is not None:
            p['position'] = str(row[idx_position]).strip() if row[idx_position] else ''
        if idx_sub_pos is not None:
            p['sub_position'] = str(row[idx_sub_pos]).strip() if row[idx_sub_pos] else ''
        if idx_mv is not None:
            mv = row[idx_mv]
            p['market_value'] = int(mv) if mv is not None else None
        if idx_hmv is not None:
            hmv = row[idx_hmv]
            p['highest_market_value'] = int(hmv) if hmv is not None else None
        if idx_club is not None:
            p['club'] = str(row[idx_club]).strip() if row[idx_club] else ''

        if p.get('name') and p.get('dob') and p.get('country'):
            players.append(p)

    wb.close()
    return players


def enrich_from_transfermarket(registry, audit_log, unmatched):
    """Match TransferMarket players to registry entries using triple constraint."""
    tm_players = load_transfermarket_players()
    matched_count = 0
    unmatched_count = 0

    for tm_player in tm_players:
        best_match = None
        best_sim = 0

        for reg in registry:
            if reg['dob'] != tm_player['dob']:
                continue
            if normalize_country(reg['country']) != normalize_country(tm_player['country']):
                continue
            sim = name_similarity(reg['name'], tm_player['name'])
            if sim >= NAME_SIMILARITY_THRESHOLD and sim > best_sim:
                best_sim = sim
                best_match = reg

        if best_match:
            best_match['market_value'] = tm_player.get('market_value') or best_match.get('market_value')
            best_match['highest_market_value'] = tm_player.get('highest_market_value') or best_match.get('highest_market_value')
            if tm_player.get('position') and not best_match.get('position'):
                best_match['position'] = tm_player['position']
            if tm_player.get('sub_position') and not best_match.get('position'):
                best_match['position'] = tm_player['sub_position']
            if tm_player.get('club') and not best_match.get('club'):
                best_match['club'] = tm_player['club']
            matched_count += 1

            audit_log.append({
                'action': 'ENRICHED_TM',
                'player_id': best_match['player_id'],
                'name': best_match['name'],
                'country': best_match['country'],
                'dob': best_match['dob'],
                'from_year': 'TransferMarket',
                'name_in_source': tm_player['name'],
            })
        else:
            unmatched_count += 1
            unmatched.append({
                'source': 'TransferMarket',
                'name': tm_player['name'],
                'country': tm_player['country'],
                'dob': tm_player['dob'],
                'reason': 'No matching registry player found',
            })

    return matched_count, unmatched_count


# Phase C2: Enrich from StatsBomb

def get_wc_match_ids():
    """Get set of World Cup match IDs from StatsBomb matches.csv."""
    wc_ids = set()
    filepath = os.path.join(STATSBOMB_CSV, 'matches.csv')
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            comp = row.get('competition.competition_name', '')
            if comp == 'FIFA World Cup':
                wc_ids.add(row['match_id'])
    return wc_ids


def load_statsbomb_lineups_wc(wc_match_ids):
    """Load lineups for World Cup matches only."""
    appearances = defaultdict(int)
    player_info = {}
    filepath = os.path.join(STATSBOMB_CSV, 'lineups.csv')
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['match_id'] not in wc_match_ids:
                continue
            pid = row['player_id']
            appearances[pid] += 1
            if pid not in player_info:
                player_info[pid] = {
                    'name': row.get('player_name', ''),
                    'country': row.get('country.name', ''),
                    'team': row.get('team', ''),
                }
    return appearances, player_info


def load_statsbomb_shots_wc(wc_match_ids):
    """Load shots for World Cup matches, aggregate xG and goals by player name + team."""
    shot_stats = defaultdict(lambda: {'xg': 0.0, 'goals': 0, 'player_name': '', 'team': ''})
    filepath = os.path.join(STATSBOMB_CSV, 'shots.csv')
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['match_id'] not in wc_match_ids:
                continue
            # Shots use 'player' column (full name), not 'player_id'
            player_name = row.get('player', '').strip()
            team = row.get('team', '').strip()
            key = (player_name, team)
            try:
                xg_val = float(row.get('statsbomb_xg', 0))
            except (ValueError, TypeError):
                xg_val = 0
            shot_stats[key]['xg'] += xg_val
            if row.get('outcome_name', '') == 'Goal':
                shot_stats[key]['goals'] += 1
            shot_stats[key]['player_name'] = player_name
            shot_stats[key]['team'] = team
    return shot_stats


def enrich_from_statsbomb(registry, audit_log, unmatched):
    """Enrich registry with StatsBomb World Cup data (appearances, xG, goals)."""
    wc_match_ids = get_wc_match_ids()
    report(f"  StatsBomb WC matches found: {len(wc_match_ids)}")

    appearances, player_info = load_statsbomb_lineups_wc(wc_match_ids)
    report(f"  StatsBomb WC lineup entries: {sum(appearances.values())}")

    shot_stats = load_statsbomb_shots_wc(wc_match_ids)
    report(f"  StatsBomb WC shot-takers: {len(shot_stats)}")

    matched_count = 0
    unmatched_count = 0
    processed = set()

    # Match lineup players to registry by country + name
    for pid, info in player_info.items():
        sb_name = info['name']
        sb_country = info['country']
        sb_apps = appearances.get(pid, 0)

        best_match = None
        best_sim = 0

        for reg in registry:
            if normalize_country(reg['country']) != normalize_country(sb_country):
                continue
            sim = name_similarity(reg['name'], sb_name)
            if sim >= NAME_SIMILARITY_THRESHOLD and sim > best_sim:
                best_sim = sim
                best_match = reg

        if best_match:
            pid_key = best_match['player_id']
            if pid_key not in processed:
                processed.add(pid_key)
                best_match['statsbomb_appearances'] = sb_apps
                matched_count += 1
                audit_log.append({
                    'action': 'ENRICHED_SB_LINEUP',
                    'player_id': best_match['player_id'],
                    'name': best_match['name'],
                    'country': best_match['country'],
                    'dob': best_match['dob'],
                    'from_year': 'StatsBomb',
                    'name_in_source': sb_name,
                })

    # Match shot-takers to registry for xG and goals
    for (player_name, team), stats in shot_stats.items():
        best_match = None
        best_sim = 0

        # Determine country from team name (StatsBomb team names = country for national teams)
        team_country = team

        for reg in registry:
            # Match by country (team name) and name similarity
            if normalize_country(reg['country']) != normalize_country(team_country):
                continue
            sim = name_similarity(reg['name'], player_name)
            if sim >= NAME_SIMILARITY_THRESHOLD and sim > best_sim:
                best_sim = sim
                best_match = reg

        if best_match:
            pid_key = best_match['player_id']
            best_match['statsbomb_xg'] = round(best_match.get('statsbomb_xg', 0) + stats['xg'], 2)
            best_match['statsbomb_goals'] = best_match.get('statsbomb_goals', 0) + stats['goals']
            if pid_key not in processed:
                matched_count += 1
                processed.add(pid_key)
            audit_log.append({
                'action': 'ENRICHED_SB_SHOT',
                'player_id': best_match['player_id'],
                'name': best_match['name'],
                'country': best_match['country'],
                'dob': best_match['dob'],
                'from_year': 'StatsBomb',
                'name_in_source': player_name,
            })
        else:
            unmatched_count += 1
            if unmatched_count <= 100:
                unmatched.append({
                    'source': 'StatsBomb',
                    'name': player_name,
                    'country': team_country,
                    'dob': '',
                    'reason': 'No matching registry player found',
                })

    return matched_count, unmatched_count


# Phase D: Output Generation

def write_registry(registry, filepath):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Registry"

    headers = [
        'Player ID', 'Name', 'Country', 'Country Normalized', 'DOB', 'Position',
        'Club', 'Height', 'Years', 'Total Caps', 'Total Goals',
        'Caps 2014', 'Goals 2014', 'Caps 2018', 'Goals 2018',
        'Caps 2022', 'Goals 2022', 'Caps 2026', 'Goals 2026',
        'Market Value', 'Highest Market Value', 'TM Position', 'TM Club',
        'SB Goals', 'SB Assists', 'SB Minutes', 'SB xG', 'SB Appearances',
    ]
    ws.append(headers)

    for p in registry:
        ws.append([
            p['player_id'],
            p['name'],
            p['country'],
            p['country_normalized'],
            p['dob'],
            p.get('position', ''),
            p.get('club', ''),
            p.get('height', ''),
            ', '.join(str(y) for y in p.get('years', [])),
            p.get('total_caps', 0),
            p.get('total_goals', 0),
            p.get('caps_2014'),
            p.get('goals_2014'),
            p.get('caps_2018'),
            p.get('goals_2018'),
            p.get('caps_2022'),
            p.get('goals_2022'),
            p.get('caps_2026'),
            p.get('goals_2026'),
            p.get('market_value'),
            p.get('highest_market_value'),
            p.get('tm_position', ''),
            p.get('tm_club', ''),
            p.get('statsbomb_goals', 0),
            p.get('statsbomb_assists', 0),
            p.get('statsbomb_minutes', 0),
            p.get('statsbomb_xg', 0.0),
            p.get('statsbomb_appearances', 0),
        ])

    # Auto-adjust column widths
    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            if cell.value:
                max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = min(max_len + 2, 40)

    wb.save(filepath)
    return len(registry)


def write_aliases(aliases, filepath):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Aliases"
    ws.append(['Player ID', 'Registry Name', 'Alias', 'Source'])
    for a in aliases:
        ws.append([a['player_id'], a['registry_name'], a['alias'], a['source']])
    wb.save(filepath)
    return len(aliases)


def write_audit(audit_log, filepath):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Audit"
    ws.append(['Action', 'Player ID', 'Name', 'Country', 'DOB', 'From Year', 'Name in Source'])
    for a in audit_log:
        ws.append([a['action'], a['player_id'], a['name'], a['country'], a['dob'], a['from_year'], a['name_in_source']])
    wb.save(filepath)
    return len(audit_log)


def write_unmatched(unmatched, filepath):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Unmatched"
    ws.append(['Source', 'Name', 'Country', 'DOB', 'Reason'])
    for u in unmatched:
        ws.append([u['source'], u['name'], u['country'], u['dob'], u['reason']])
    wb.save(filepath)
    return len(unmatched)


def write_report(report_text, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(report_text)
    return len(report_text)


# Main Pipeline

def main():
    global report_lines
    report_lines = []
    start_time = datetime.datetime.now()

    report("=" * 60)
    report("WORLD CUP PLAYER REGISTRY BUILDER")
    report("=" * 60)
    report(f"Started: {start_time.isoformat()}")
    report("")

    # Phase A1: Parse TXT files
    report("PHASE A1: Parsing Wikipedia squad text files...")
    all_players = {2014: [], 2018: [], 2022: [], 2026: []}

    for year, path in [(2014, TXT_2014), (2018, TXT_2018), (2022, TXT_2022)]:
        players = parse_txt_file(path, year)
        all_players[year] = players
        report(f"  {year}: {len(players)} players parsed")

    # Phase A2: Parse 2026 squad
    report("")
    report("PHASE A2: Parsing 2026 squad from Master Data.xlsx...")
    players_2026 = parse_2026_squad()
    all_players[2026] = players_2026
    report(f"  2026: {len(players_2026)} players parsed")

    # Phase B: Build Registry
    report("")
    report("PHASE B: Building registry with triple-constraint matching...")
    registry, aliases, audit_log = build_registry(all_players)
    report(f"  Registry entries: {len(registry)}")
    report(f"  Aliases recorded: {len(aliases)}")
    report(f"  Audit entries: {len(audit_log)}")

    # Phase C1: Enrich from TransferMarket
    report("")
    report("PHASE C1: Enriching from TransferMarket...")
    unmatched_tm = []
    tm_matched, tm_unmatched = enrich_from_transfermarket(registry, audit_log, unmatched_tm)
    report(f"  Matched: {tm_matched}, Unmatched: {tm_unmatched}")

    # Phase C2: Enrich from StatsBomb
    report("")
    report("PHASE C2: Enriching from StatsBomb...")
    unmatched_sb = []
    sb_matched, sb_unmatched = enrich_from_statsbomb(registry, audit_log, unmatched_sb)
    report(f"  Matched: {sb_matched}, Unmatched: {sb_unmatched}")

    # Combine unmatched
    all_unmatched = unmatched_tm + unmatched_sb

    # Phase D: Output
    report("")
    report("PHASE D: Writing output files...")

    reg_count = write_registry(registry, OUT_REGISTRY)
    report(f"  {OUT_REGISTRY}: {reg_count} players")

    alias_count = write_aliases(aliases, OUT_ALIASES)
    report(f"  {OUT_ALIASES}: {alias_count} aliases")

    audit_count = write_audit(audit_log, OUT_AUDIT)
    report(f"  {OUT_AUDIT}: {audit_count} entries")

    unm_count = write_unmatched(all_unmatched, OUT_UNMATCHED)
    report(f"  {OUT_UNMATCHED}: {unm_count} unmatched records")

    # Summary stats
    report("")
    report("=" * 60)
    report("SUMMARY")
    report("=" * 60)

    years_count = defaultdict(int)
    for p in registry:
        for y in p.get('years', []):
            years_count[y] += 1
    for y in [2014, 2018, 2022, 2026]:
        report(f"  Players in {y}: {years_count.get(y, 0)}")

    total_players_all_years = sum(years_count.values())
    report(f"  Total player-year participations: {total_players_all_years}")
    report(f"  Unique players: {len(registry)}")

    enriched_tm = sum(1 for p in registry if p.get('market_value'))
    enriched_sb = sum(1 for p in registry if p.get('statsbomb_appearances', 0) > 0)
    report(f"  Enriched by TransferMarket: {enriched_tm}")
    report(f"  Enriched by StatsBomb: {enriched_sb}")

    end_time = datetime.datetime.now()
    elapsed = (end_time - start_time).total_seconds()
    report(f"")
    report(f"Finished: {end_time.isoformat()}")
    report(f"Elapsed: {elapsed:.1f} seconds")

    report_text = "\n".join(report_lines)
    write_report(report_text, OUT_REPORT)
    print(f"\nReport written to {OUT_REPORT}")


if __name__ == '__main__':
    main()
