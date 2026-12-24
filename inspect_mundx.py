import json, re
from bs4 import BeautifulSoup

with open("data_raw/mundx/result_contract.json", encoding="utf-8") as f:
    rc = json.load(f)
print("=== result_contract.json ===")
if isinstance(rc, dict):
    for k, v in rc.items():
        if isinstance(v, (dict, list)):
            print(f"  {k}: {type(v).__name__} len={len(v)}")
        else:
            print(f"  {k}: {str(v)[:100]}")

print("\n=== data_index.html links ===")
soup = BeautifulSoup(open("data_raw/mundx/data_index.html", encoding="utf-8"), "html.parser")
for a in soup.find_all("a", href=True):
    h = a["href"]
    if any(x in h for x in ["json", "csv", "data", "parquet", "zip", "geo", "topo"]):
        print(" ", h, "->", a.get_text(strip=True)[:60])

print("\n=== results_2023.html refs ===")
txt = open("data_raw/mundx/results_2023.html", encoding="utf-8").read()
for m in sorted(set(re.findall(r"""["']([^"']*(?:json|geojson|csv|topojson|assets)[^"']*)["']""", txt))):
    if len(m) < 120:
        print(" ", m)

print("\n=== national.js refs ===")
js = open("data_raw/mundx/national.js", encoding="utf-8").read()
for m in sorted(set(re.findall(r"""["']([^"']*(?:json|data/|states/|index)[^"']*)["']""", js))):
    if len(m) < 120:
        print(" ", m)

print("\n=== HTML Briefings Summary ===")
for fname in ["voter_register_growth.html", "vote_spread.html", "one_party.html", "polling_place.html", "urban_rural.html"]:
    s = BeautifulSoup(open(f"data_raw/mundx/{fname}", encoding="utf-8"), "html.parser")
    tables = s.find_all("table")
    print(f"\n--- {fname}: {len(tables)} table(s) ---")
    for i, t in enumerate(tables):
        rows = t.find_all("tr")
        hdr = [th.get_text(" ", strip=True) for th in rows[0].find_all(["th", "td"])] if rows else []
        print(f"  Table {i}: {len(rows)} rows, cols={hdr}")
        if rows and len(rows) > 1:
            sample = [td.get_text(" ", strip=True) for td in rows[1].find_all(["th", "td"])]
            print(f"    sample row 1: {sample}")
    # Also check embedded JSON or script data
    for sc in s.find_all("script"):
        st = sc.string or ""
        if any(k in st for k in ["const DATA", "window.", "labels", "datasets", "json"]):
            if "umami" not in st and "schema.org" not in st and len(st) > 50:
                print(f"  Script snippet ({len(st)} chars): {st[:180].replace(chr(10), ' ')}")
