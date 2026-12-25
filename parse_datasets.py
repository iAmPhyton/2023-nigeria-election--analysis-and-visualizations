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

#Voter register growth (2023 -> 2026)
vrg = parse_tables("data_raw/mundx/voter_register_growth.html")
print(f"voter_register_growth tables: {len(vrg)}")
for i, ndc in enumerate(vrg):
    print(f"  [{i}] shape={ndc.shape}, cols={list(ndc.columns)}")
    ndc.to_csv(f"data_clean/voter_register_growth_t{i}.csv", index=False)

#Vote spread (Pareto / Lorenz)
vs = parse_tables("data_raw/mundx/vote_spread.html")
print(f"vote_spread tables: {len(vs)}")
for i, ndc in enumerate(vs):
    print(f"  [{i}] shape={ndc.shape}")
    print(ndc.to_string(index=False))
    ndc.to_csv(f"data_clean/vote_spread_t{i}.csv", index=False)

#One-party PUs
op = parse_tables("data_raw/mundx/one_party.html")
print(f"\none_party tables: {len(op)}")
for i, ndc in enumerate(op):
    print(f"  [{i}] shape={ndc.shape}")
    print(ndc.to_string(index=False))
    ndc.to_csv(f"data_clean/one_party_t{i}.csv", index=False)

#Polling place (venue types)
pp = parse_tables("data_raw/mundx/polling_place.html")
print(f"\npolling_place tables: {len(pp)}")
for i, ndc in enumerate(pp):
    print(f"  [{i}] shape={ndc.shape}")
    print(ndc.to_string(index=False))
    ndc.to_csv(f"data_clean/polling_place_t{i}.csv", index=False)

#Urban / Rural
ur = parse_tables("data_raw/mundx/urban_rural.html")
print(f"\nurban_rural tables: {len(ur)}")
for i, ndc in enumerate(ur):
    print(f"  [{i}] shape={ndc.shape}")
    print(ndc.to_string(index=False))
    ndc.to_csv(f"data_clean/urban_rural_t{i}.csv", index=False) 