"""Final: Scrape player stats and update config.py"""
import requests, pandas as pd, time, sys, re
from io import StringIO

sys.stdout.reconfigure(encoding='utf-8')
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

PLAYER_WIKI = {
    "Kylian Mbappé": "Kylian_Mbapp%C3%A9", "Erling Haaland": "Erling_Haaland",
    "Vinicius Jr": "Vin%C3%ADcius_J%C3%BAnior", "Harry Kane": "Harry_Kane",
    "Lautaro Martínez": "Lautaro_Mart%C3%ADnez", "Julián Álvarez": "Juli%C3%A1n_%C3%81lvarez",
    "Lamine Yamal": "Lamine_Yamal", "Álvaro Morata": "%C3%81lvaro_Morata",
    "Rodrygo": "Rodrygo", "Raphinha": "Raphinha",
    "Jamal Musiala": "Jamal_Musiala", "Kai Havertz": "Kai_Havertz",
    "Memphis Depay": "Memphis_Depay", "Cody Gakpo": "Cody_Gakpo",
    "Cristiano Ronaldo": "Cristiano_Ronaldo", "Rafael Leão": "Rafael_Le%C3%A3o",
    "Mohamed Salah": "Mohamed_Salah", "Heung-min Son": "Son_Heung-min",
    "Luis Díaz": "Luis_D%C3%ADaz", "Darwin Núñez": "Darwin_N%C3%BA%C3%B1ez",
    "Alexander Isak": "Alexander_Isak", "Christian Pulisic": "Christian_Pulisic",
    "Jonathan David": "Jonathan_David",
}

def scrape_player(url_name):
    url = f"https://en.wikipedia.org/wiki/{url_name}"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    
    # Find national team table: columns [National team, Year, Apps, Goals]
    nat_apps, nat_goals = 0, 0
    for t in tables:
        if isinstance(t.columns, pd.MultiIndex):
            continue
        cols = [str(c).lower() for c in t.columns]
        if len(cols) >= 4 and 'year' in cols and 'apps' in cols and 'goals' in cols:
            for _, row in t.iterrows():
                if str(row.iloc[0]).strip().lower() == 'total':
                    try:
                        nat_apps = int(float(str(row.iloc[2]).replace(',', '')))  # col 2 = Apps
                        nat_goals = int(float(str(row.iloc[3]).replace(',', ''))) # col 3 = Goals
                    except (ValueError, IndexError):
                        pass
            break
    
    # Find club career table, get latest season
    club_goals, club_apps = 0, 0
    for t in tables:
        cols_flat = ' '.join([str(c).lower() for c in t.columns])
        if 'season' in cols_flat and 'apps' in cols_flat and 'goals' in cols_flat:
            # Find columns: 'Apps' is typically col 3 (0=Club, 1=Season, 2=Division, 3=Apps, 4=Goals for MultiIndex)
            apps_col = 3 if isinstance(t.columns, pd.MultiIndex) else 2
            goals_col = 4 if isinstance(t.columns, pd.MultiIndex) else 3
            for _, row in t.iterrows():
                first = str(row.iloc[0]).strip().lower()
                if 'career total' in first:
                    break  # stop at final career total row
                if 'total' in first:
                    continue  # skip club subtotal rows
                try:
                    a = int(float(str(row.iloc[apps_col]).replace(',', '')))
                    g = int(float(str(row.iloc[goals_col]).replace(',', '')))
                    if a > 0:
                        club_apps = a
                        club_goals = g
                except (ValueError, IndexError):
                    continue
            break
    
    g90 = round(nat_goals / nat_apps, 2) if nat_apps > 0 else 0.5
    gs = round(min((club_goals / club_apps) * 0.5, 0.50), 2) if club_apps > 0 else 0.15
    
    return {'g90': g90, 'share': gs, 'nat_g': nat_goals, 'nat_a': nat_apps, 'club_g': club_goals, 'club_a': club_apps}

if __name__ == '__main__':
    is_pt = {"Kylian Mbappé","Erling Haaland","Harry Kane","Álvaro Morata","Kai Havertz","Memphis Depay","Cristiano Ronaldo","Mohamed Salah","Heung-min Son","Alexander Isak","Christian Pulisic","Jonathan David"}
    
    results = {}
    for name, url_name in PLAYER_WIKI.items():
        try:
            d = scrape_player(url_name)
            results[name] = d
            print(f"{name:<22} | NT: {d['nat_g']:>3}G/{d['nat_a']:<3}A | Club: {d['club_g']:>2}G/{d['club_a']:<2}A | g90={d['g90']:.2f} share={d['share']:.2f}")
        except Exception as e:
            print(f"{name:<22} | ERROR: {e}")
        time.sleep(0.8)
    
    # Generate config lines
    print(f"\n{'='*80}")
    print(f"Scraped {len(results)}/{len(PLAYER_WIKI)} players\n")
    for name, d in results.items():
        pt = 'True' if name in is_pt else 'False'
        print(f'    {{"name": "{name}", "team": "PLACEHOLDER", "goals_per_90": {d["g90"]}, "goal_share": {d["share"]}, "is_penalty_taker": {pt}}},')
