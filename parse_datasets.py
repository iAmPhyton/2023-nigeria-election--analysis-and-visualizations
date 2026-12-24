import json, os, re
from bs4 import BeautifulSoup
import pandas as pd

os.makedirs("data_clean", exist_ok=True)

def parse_tables(html_path):
    soup = BeautifulSoup(open(html_path, encoding="utf-8"), "html.parser")
    out = []
    for t in soup.find_all("table"):
        rows = []
        for tr in t.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        if len(rows) > 1:
            out.append(pd.DataFrame(rows[1:], columns=rows[0]))
    return out

# 1. Voter register growth (2023 -> 2026)
vrg = parse_tables("data_raw/mundx/voter_register_growth.html")
print(f"voter_register_growth tables: {len(vrg)}")
for i, df in enumerate(vrg):
    print(f"  [{i}] shape={df.shape}, cols={list(df.columns)}")
    df.to_csv(f"data_clean/voter_register_growth_t{i}.csv", index=False)

# 2. Vote spread (Pareto / Lorenz)
vs = parse_tables("data_raw/mundx/vote_spread.html")
print(f"vote_spread tables: {len(vs)}")
for i, df in enumerate(vs):
    print(f"  [{i}] shape={df.shape}")
    print(df.to_string(index=False))
    df.to_csv(f"data_clean/vote_spread_t{i}.csv", index=False)

# 3. One-party PUs
op = parse_tables("data_raw/mundx/one_party.html")
print(f"\none_party tables: {len(op)}")
for i, df in enumerate(op):
    print(f"  [{i}] shape={df.shape}")
    print(df.to_string(index=False))
    df.to_csv(f"data_clean/one_party_t{i}.csv", index=False)

# 4. Polling place (venue types)
pp = parse_tables("data_raw/mundx/polling_place.html")
print(f"\npolling_place tables: {len(pp)}")
for i, df in enumerate(pp):
    print(f"  [{i}] shape={df.shape}")
    print(df.to_string(index=False))
    df.to_csv(f"data_clean/polling_place_t{i}.csv", index=False)

# 5. Urban / Rural
ur = parse_tables("data_raw/mundx/urban_rural.html")
print(f"\nurban_rural tables: {len(ur)}")
for i, df in enumerate(ur):
    print(f"  [{i}] shape={df.shape}")
    print(df.to_string(index=False))
    df.to_csv(f"data_clean/urban_rural_t{i}.csv", index=False)
