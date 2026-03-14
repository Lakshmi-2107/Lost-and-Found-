import pandas as pd
import os

df = pd.read_csv("data/lost_items.csv")

df = df.dropna()

df = df.drop_duplicates(subset=["product_name", "lost_description"])

def standardize_category(name):

    name = name.lower()

    if "phone" in name or "iphone" in name:
        return "electronics"

    if "laptop" in name or "macbook" in name:
        return "electronics"

    if "bag" in name or "backpack" in name:
        return "bag"

    if "watch" in name:
        return "accessory"

    if "charger" in name or "usb" in name:
        return "accessory"

    return "other"

df["category"] = df["product_name"].apply(standardize_category)

df["image_path"] = df.index.map(lambda x: f"images/{x}.jpg")

df["search_text"] = (
    df["product_name"].astype(str) + " " +
    df["description"].astype(str) + " " +
    df["lost_description"].astype(str)
)

df = df.head(550)

df.to_csv("data/lost_found_dataset_cleaned.csv", index=False)

print("Final dataset created:", len(df))