"""Download the example scenes for the app's "Map a region" tab: real Sentinel-2 true-colour images (10 m/pixel).

    pip install rasterio          # only needed for this script
    python scripts/fetch_scenes.py

Uses Microsoft Planetary Computer's free Sentinel-2 Level-2A catalogue (no account needed). For each place it picks
the clearest summer acquisition, reads a square window of the 10 m true-colour image ("visual" asset) around it,
and saves a JPEG plus assets/scenes/scenes.json. Contains modified Copernicus Sentinel data.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import src  # noqa: E402,F401  (sets up SSL certificates)
from src.paths import SCENES_DIR  # noqa: E402

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
SIZE = 1280  # pixels = 12.8 km at 10 m per pixel

# Places in Europe (EuroSAT was collected over Europe) chosen for a mix of land-use types
PLACES = [
    {"id": "koblenz", "name": "Koblenz, Germany", "lon": 7.595, "lat": 50.355,
     "about": "Rhine and Moselle confluence: city, rivers, highways, vineyards, forest"},
    {"id": "rotterdam", "name": "Port of Rotterdam, Netherlands", "lon": 4.13, "lat": 51.94,
     "about": "Europe's largest port: industry, sea, highways, farmland"},
    {"id": "cremona", "name": "Po Valley near Cremona, Italy", "lon": 10.02, "lat": 45.12,
     "about": "Intensive farmland along the river Po"},
    {"id": "annecy", "name": "Lake Annecy, France", "lon": 6.165, "lat": 45.86,
     "about": "Alpine lake, town, pasture and forested mountains"},
]


def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def candidates(lon, lat):
    """Clear-sky summer acquisitions covering the point, clearest first."""
    items = []
    for year in (2024, 2023):
        found = post_json(STAC, {
            "collections": ["sentinel-2-l2a"], "limit": 20,
            "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{year}-06-01T00:00:00Z/{year}-09-15T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": 3}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        })
        items += found.get("features", [])
    return sorted(items, key=lambda f: f["properties"]["eo:cloud_cover"])


def read_window(href, lon, lat, size=SIZE):
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    with rasterio.open(href) as src_ds:
        xs, ys = transform("EPSG:4326", src_ds.crs, [lon], [lat])
        row, col = src_ds.index(xs[0], ys[0])
        window = Window(col - size // 2, row - size // 2, size, size)
        if window.col_off < 0 or window.row_off < 0 or window.col_off + size > src_ds.width \
                or window.row_off + size > src_ds.height:
            return None
        return np.moveaxis(src_ds.read([1, 2, 3], window=window), 0, -1)


def usable(img):
    """No missing data at a tile edge, and little cloud (very bright, grey pixels; bright roofs count too, hence 5%)."""
    if img is None:
        return False
    nodata = (img.max(axis=-1) == 0).mean()
    cloud = ((img.min(axis=-1) > 200) & (img.max(axis=-1) - img.min(axis=-1) < 25)).mean()
    return nodata < 0.001 and cloud < 0.05


def main():
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    token = get_json(TOKEN)["token"]
    index = SCENES_DIR / "scenes.json"
    done = {m["id"]: m for m in json.loads(index.read_text())} if index.exists() else {}
    meta = []
    for place in PLACES:
        if place["id"] in done and (SCENES_DIR / done[place["id"]]["file"]).exists():
            meta.append(done[place["id"]])
            print(f"{place['name']}: already downloaded")
            continue
        print(f"{place['name']}: searching...")
        for item in candidates(place["lon"], place["lat"]):
            img = read_window(item["assets"]["visual"]["href"] + "?" + token, place["lon"], place["lat"])
            if usable(img):
                date = item["properties"]["datetime"][:10]
                Image.fromarray(img).save(SCENES_DIR / f"{place['id']}.jpg", quality=92)
                meta.append({**place, "date": date, "item": item["id"], "file": f"{place['id']}.jpg",
                             "size_px": SIZE, "metres_per_pixel": 10,
                             "attribution": f"Contains modified Copernicus Sentinel data {date[:4]}"})
                print(f"  saved {place['id']}.jpg ({date}, cloud {item['properties']['eo:cloud_cover']:.2f}%)")
                break
        else:
            print("  no usable acquisition found; skipped")
    index.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(meta)} scenes to {SCENES_DIR}")


if __name__ == "__main__":
    main()
