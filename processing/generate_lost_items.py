import pandas as pd
import ollama
from tqdm import tqdm

df = pd.read_csv("data/scraped_products.csv")

lost_items = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating lost reports"):

    prompt = f"""
Create a VERY SHORT lost-item report.

Product: {row['product_name']}

Rules:
- maximum 5 words
- no punctuation
Example: black headphones lost library
"""

    response = ollama.chat(
        model="phi3",
        messages=[{"role": "user", "content": prompt}]
    )

    lost_description = response["message"]["content"].strip()

    lost_items.append({
        "product_name": row["product_name"],
        "description": row["description"],
        "price": row["price"],
        "image_url": row["image_url"],
        "lost_description": lost_description
    })

    print(lost_description)

pd.DataFrame(lost_items).to_csv("data/lost_items.csv", index=False)

print("Finished generating lost reports")