import pandas as pd
import numpy as np
import pickle
import os
import torch
import open_clip

from PIL import Image
from sentence_transformers import SentenceTransformer

df = pd.read_csv("data/lost_found_dataset_cleaned.csv")

text_model = SentenceTransformer("all-MiniLM-L6-v2")

device = "cuda" if torch.cuda.is_available() else "cpu"

clip_model, preprocess, tokenizer = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="openai"
)

clip_model = clip_model.to(device)

text_embeddings = text_model.encode(
    df["search_text"].tolist(),
    normalize_embeddings=True
)

image_embeddings = []

for path in df["image_path"]:

    if os.path.exists(path):

        image = preprocess(Image.open(path)).unsqueeze(0).to(device)

        with torch.no_grad():
            emb = clip_model.encode_image(image)

        emb = emb / emb.norm(dim=-1, keepdim=True)

        image_embeddings.append(emb.cpu().numpy()[0])

    else:
        image_embeddings.append(np.zeros(512))

image_embeddings = np.array(image_embeddings)

combined_embeddings = np.concatenate(
    [text_embeddings * 2, image_embeddings * 1.5],
    axis=1
)

with open("data/lost_found_embeddings.pkl", "wb") as f:
    pickle.dump(combined_embeddings, f)

print("Embeddings created:", combined_embeddings.shape)