import os, requests

os.makedirs("data_raw/geo", exist_ok=True)
headers = {"User-Agent": "Mozilla/5.0"}

for level, outname in [("ADM1", "nigeria_adm1.geojson"), ("ADM2", "nigeria_adm2.geojson")]:
    api_url = f"https://www.geoboundaries.org/api/current/gbOpen/NGA/{level}/"
    try:
        r = requests.get(api_url, headers=headers, timeout=30)
        print(level, "API status:", r.status_code)
        meta = r.json()
        gj_url = meta.get("simplifiedGeometryGeoJSON") or meta.get("gjDownloadURL")
        print(level, "download url:", gj_url)
        if gj_url:
            g = requests.get(gj_url, headers=headers, timeout=60)
            print(level, "geojson status:", g.status_code, "bytes:", len(g.content))
            if g.status_code == 200 and len(g.content) > 1000:
                with open(os.path.join("data_raw/geo", outname), "wb") as f:
                    f.write(g.content)
    except Exception as e:
        print(level, "ERROR:", e)
