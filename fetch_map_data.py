import os
import requests

os.makedirs("data_raw/mundx_map", exist_ok=True)
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

urls = {
    "states.json": "https://mundx.com/assets/2023-map/data/states.json",
    "lgas.json": "https://mundx.com/assets/2023-map/data/lgas.json",
    "wards-index.json": "https://mundx.com/assets/2023-map/data/wards-index.json",
    "map_index.html": "https://mundx.com/assets/2023-map/index.html",
    # Public GeoJSON for Nigeria 36 states + FCT
    "nigeria_states.geojson": "https://raw.githubusercontent.com/deldersveld/topojson/master/countries/nigeria/nigeria-states.json",
    "nigeria_states_alt.geojson": "https://raw.githubusercontent.com/codefornigeria/geojson/master/nigeria-states.geojson",
    "nigeria_states_wm.geojson": "https://raw.githubusercontent.com/wmgeolab/geoBoundaries/9469f09/releaseData/gbOpen/NGA/ADM1/geoBoundaries-NGA-ADM1_simplified.geojson",
    "nigeria_lgas_wm.geojson": "https://raw.githubusercontent.com/wmgeolab/geoBoundaries/9469f09/releaseData/gbOpen/NGA/ADM2/geoBoundaries-NGA-ADM2_simplified.geojson",
}

for fname, url in urls.items():
    out = os.path.join("data_raw/mundx_map", fname)
    try:
        r = requests.get(url, headers=headers, timeout=45)
        print(f"{fname}: status={r.status_code}, bytes={len(r.content)}, type={r.headers.get('Content-Type')}")
        if r.status_code == 200:
            with open(out, "wb") as f:
                f.write(r.content)
    except Exception as e:
        print(f"{fname}: ERROR {e}")
