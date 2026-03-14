import pandas as pd
import requests
import os

df = pd.read_csv("data/scraped_products.csv")

os.makedirs("images", exist_ok=True)

for i, row in df.iterrows():

    path = f"images/{i}.jpg"

    if os.path.exists(path):
        print("Skipping", i)
        continue

    url = row["image_url"]

    if url.startswith("imgs/"):
        url = "https://demoblaze.com/" + url

    try:
        img = requests.get(url).content

        with open(path, "wb") as f:
            f.write(img)

        print("Downloaded", i)

    except:
        print("Failed:", url)

print("Image download process complete")