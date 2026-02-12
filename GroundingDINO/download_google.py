import os
from google_images_search import GoogleImagesSearch

# ====== 配置 ======
API_KEY = 'AIzaSyAvgZuCizS-RKKtlM6bJIk1y8AIyOAqzpo'
CX = 'c3b36a6702737411c'


QUERY_CLASS = "Hammer"
OUT_DIR = f"download_google_{QUERY_CLASS}"
NUM_IMAGES = 30

os.makedirs(OUT_DIR, exist_ok=True)

gis = GoogleImagesSearch(API_KEY, CX)

search_params = {
    "q": f"A photo of a {QUERY_CLASS}",
   "q": f'{QUERY_CLASS} tool on white background -logo -vector -illustration -drawing -cartoon -poster -meme -thor',
    "searchType": "image",
    "imgType": "photo",
    "imgColorType": "color",
    "lr": "lang_en",
    "safe": "active",
}

gis.search(search_params=search_params)

start_idx = len([f for f in os.listdir(OUT_DIR) if f.startswith(QUERY_CLASS)])

for i, image in enumerate(gis.results(), start=start_idx):
    image.download(OUT_DIR)

    src = image.path
    _, ext = os.path.splitext(src)
    if not ext:
        ext = ".jpg"

    dst = os.path.join(OUT_DIR, f"{QUERY_CLASS}_{i:04d}{ext}")
    os.replace(src, dst)
    print("saved:", dst)

print("Done.")
