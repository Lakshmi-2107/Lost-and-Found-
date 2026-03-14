import requests
import pandas as pd

products = []

dummy = requests.get("https://dummyjson.com/products?limit=100").json()["products"]

for item in dummy:
    products.append({
        "product_name": item["title"],
        "description": item["description"],
        "price": item["price"],
        "image_url": item["thumbnail"]
    })

fake = requests.get("https://fakestoreapi.com/products").json()

for item in fake:
    products.append({
        "product_name": item["title"],
        "description": item["description"],
        "price": item["price"],
        "image_url": item["image"]
    })

categories = ["phone","notebook","monitor"]

for cat in categories:

    response = requests.post(
        "https://api.demoblaze.com/bycat",
        json={"cat":cat}
    )

    data = response.json()["Items"]

    for item in data:

        products.append({
            "product_name": item["title"],
            "description": item["desc"],
            "price": item["price"],
            "image_url": item["img"]
        })

df = pd.DataFrame(products)

df = df.drop_duplicates(subset=["product_name"])

df.to_csv("data/scraped_products.csv", index=False)

print("Total products:", len(df))