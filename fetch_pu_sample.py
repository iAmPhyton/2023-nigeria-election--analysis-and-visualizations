"""sampling real polling-unit venue names from Mundx's public directory search API."""
import csv
import json
import os
import time
import urllib.request

API_URL = "https://mundx.com/polling-units/api/search"
OUT_CSV = "data_raw/mundx_pu_sample.csv"

#Diversifying states across all 6 geopolitical zones
STATES = [
    ("01", "Abia"),
    ("04", "Anambra"),
    ("08", "Borno"),
    ("18", "Kaduna"),
    ("19", "Kano"),
    ("24", "Lagos"),
    ("31", "Plateau"),
    ("32", "Rivers"),
    ("37", "FCT"),
]
#Targeted venue queries to capture rare categories alongside un-filtered state samples
QUERIES = [
    "", "school", "hall", "palace", "kofar", "gate", "hospital", "clinic",
    "market", "kasuwa", "stadium", "playground", "church", "islamiyya",
    "tsangaya", "barracks", "police", "mosque", "masalaci", "university",
    "polytechnic", "college", "open space", "square", "junction", "quarters",
]

HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
}

def search_api(q: str, state: str = "", offset: int = 0) -> dict:
    payload = json.dumps({"q": q, "state": state, "lga": "", "ward": "", "offset": offset}).encode("utf-8")
    req = urllib.request.Request(API_URL, data=payload, headers=HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))

seen = {}
#1. Broad state-level samples (first 2 pages each across 9 states)
for code, name in STATES:
    for offset in (0, 50):
        try:
            res = search_api("", state=code, offset=offset)
            items = res.get("items", [])
            for it in items:
                seen[it["code"]] = {
                    "code": it["code"],
                    "name": it["name"],
                    "wardName": it.get("wardName", ""),
                    "lgaName": it.get("lgaName", ""),
                    "stateName": it.get("stateName", name),
                    "source_query": f"state:{code}",
                }
            if not res.get("more"):
                break
        except Exception as e:
            print(f"Warn state {code} offset {offset}: {e}")
        time.sleep(0.15)

#2. Targeted keyword samples to cover all 15 venue categories (including rare ones)
for q in QUERIES[1:]:
    try:
        res = search_api(q, state="", offset=0)
        for it in res.get("items", []):
            if it["code"] not in seen:
                seen[it["code"]] = {
                    "code": it["code"],
                    "name": it["name"],
                    "wardName": it.get("wardName", ""),
                    "lgaName": it.get("lgaName", ""),
                    "stateName": it.get("stateName", ""),
                    "source_query": f"kw:{q}",
                }
    except Exception as e:
        print(f"Warn kw {q}: {e}")
    time.sleep(0.15)

os.makedirs("data_raw", exist_ok=True)
rows = list(seen.values())
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["code", "name", "wardName", "lgaName", "stateName", "source_query"])
    w.writeheader()
    w.writerows(rows)

print(f"Saved {len(rows)} unique real polling-unit venue names to {OUT_CSV}") 