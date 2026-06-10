"""Fetch real Elo ratings from eloratings.net/World.tsv — CORRECTED"""
import urllib.request
import sys
sys.stdout.reconfigure(encoding='utf-8')

url = 'https://www.eloratings.net/World.tsv'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
resp = urllib.request.urlopen(req, timeout=15)
text = resp.read().decode('utf-8')
lines = text.strip().split('\n')

code_to_name = {
    'AR':'Argentina','BR':'Brazil','FR':'France','EN':'England','ES':'Spain',
    'DE':'Germany','PT':'Portugal','NL':'Netherlands','BE':'Belgium','MX':'Mexico',
    'US':'USA','CA':'Canada','KR':'South Korea','CH':'Switzerland','MA':'Morocco',
    'PY':'Paraguay','EC':'Ecuador','JP':'Japan','IR':'Iran','UY':'Uruguay',
    'SN':'Senegal','AT':'Austria','CO':'Colombia','HR':'Croatia','ZA':'South Africa',
    'QA':'Qatar','SD':'Scotland','AU':'Australia','CI':'Ivory Coast','TN':'Tunisia',
    'EG':'Egypt','SA':'Saudi Arabia','NO':'Norway','DZ':'Algeria','UZ':'Uzbekistan',
    'PA':'Panama','CZ':'Czechia','BA':'Bosnia and Herzegovina','HT':'Haiti',
    'TR':'Turkiye','CW':'Curacao','SE':'Sweden','NZ':'New Zealand','CV':'Cape Verde',
    'IQ':'Iraq','JO':'Jordan','CD':'DR Congo','GH':'Ghana'
}

result = {}
for line in lines:
    parts = line.split('\t')
    if len(parts) >= 4:
        code = parts[2].strip()  # Column 2 is country code
        if code in code_to_name:
            elo_str = parts[3].strip().replace('\u2212','-')  # Column 3 is Elo
            result[code_to_name[code]] = int(float(elo_str))

for name in sorted(result.keys()):
    print(f'    "{name}": {result[name]},')

print(f'\n# Total: {len(result)}/48 teams')
missing = set(code_to_name.values()) - set(result.keys())
if missing:
    print(f'# Missing: {sorted(missing)}')
