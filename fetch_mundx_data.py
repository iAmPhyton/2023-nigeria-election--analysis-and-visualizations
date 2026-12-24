import os
import requests

os.makedirs("data_raw/mundx", exist_ok=True)
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}

urls = {
    "coverage.json": "https://mundx.com/polling-units/coverage.json",
    "voter_register_growth.html": "https://mundx.com/insights/2027-voter-register-growth.html",
    "vote_spread.html": "https://mundx.com/insights/2023-vote-spread.html",
    "one_party.html": "https://mundx.com/insights/2023-one-party.html",
    "polling_place.html": "https://mundx.com/insights/2023-polling-place.html",
    "urban_rural.html": "https://mundx.com/insights/2023-urban-rural.html",
    "result_contract.json": "https://mundx.com/data/2023-presidential/result-contract.json",
    "data_index.html": "https://mundx.com/data/",
    "results_2023.html": "https://mundx.com/2023-results.html",
    "national.js": "https://mundx.com/polling-units/assets/national.js",
    "abia.html": "https://mundx.com/ng/abia/",
    "lagos.html": "https://mundx.com/ng/lagos/",
    "kano.html": "https://mundx.com/ng/kano/",
}

for fname, url in urls.items():
    out = os.path.join("data_raw/mundx", fname)
    try:
        r = requests.get(url, headers=headers, timeout=30)
        print(f"{fname}: status={r.status_code}, bytes={len(r.content)}, type={r.headers.get('Content-Type')}")
        if r.status_code == 200:
            with open(out, "wb") as f:
                f.write(r.content)
    except Exception as e:
        print(f"{fname}: ERROR {e}")
