import pickle
import numpy as np
import faiss

with open("data/lost_found_embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)

embeddings = np.array(embeddings).astype("float32")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

faiss.write_index(index, "data/lost_found_faiss.index")

print("FAISS index created with", index.ntotal, "items")