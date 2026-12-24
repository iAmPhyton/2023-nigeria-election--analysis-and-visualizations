import os
import requests

os.makedirs("data_raw", exist_ok=True)
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}

urls = {
    "insights.html": "https://mundx.com/insights.html",
    "polling_units.html": "https://mundx.com/polling-units/",
    "ng.html": "https://mundx.com/ng/",
    "dergipark_3174309.pdf": "https://dergipark.org.tr/tr/download/article-file/3174309",
}

for fname, url in urls.items():
    out = os.path.join("data_raw", fname)
    try:
        r = requests.get(url, headers=headers, timeout=30)
        print(f"{fname}: status={r.status_code}, bytes={len(r.content)}, content-type={r.headers.get('Content-Type')}")
        if r.status_code == 200:
            with open(out, "wb") as f:
                f.write(r.content)
    except Exception as e:
        print(f"{fname}: ERROR {e}")
