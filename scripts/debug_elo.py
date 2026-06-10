"""Debug Elo TSV format"""
import urllib.request
import sys
sys.stdout.reconfigure(encoding='utf-8')

url = 'https://www.eloratings.net/World.tsv'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
resp = urllib.request.urlopen(req, timeout=15)
text = resp.read().decode('utf-8')
lines = text.strip().split('\n')

print(f"Total lines: {len(lines)}")
print("\nFirst 5 lines (raw):")
for l in lines[:5]:
    parts = l.split('\t')
    print(f"  Parts: {len(parts)} -> {parts}")

print("\nLines with 'Brazil' or 'Argentina':")
for l in lines:
    if 'Brazil' in l or 'Argentina' in l.lower() or 'ARG' in l:
        parts = l.split('\t')
        print(f"  {parts}")
        break

# Also look at the header maybe
print("\nLines 6-10:")
for l in lines[5:10]:
    print(repr(l[:200]))
