# build_index_batch.py
import os
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# --- CONFIG ---
CHUNKS_CSV = "./data/chunks.csv"
INDEX_PATH = "./data/faiss.index"
META_PATH = "./data/chunk_texts.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
     # good quality
# If you still have memory issues, use: "all-MiniLM-L6-v2"
BATCH_SIZE = 64                        # reduce to 16 or 8 if segfault persists
USE_CPU = True                         # we run on CPU

# --- Safety: limit threads used by torch / numpy ---
torch.set_num_threads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

def load_chunks(path):
    df = pd.read_csv(path)
    # ensure no NaN
    df['chunk'] = df['chunk'].fillna("")
    return df['chunk'].tolist()

def build_index(chunks, model_name=EMBED_MODEL, batch_size=BATCH_SIZE):
    print("Loading embedding model:", model_name)
    model = SentenceTransformer(model_name)
    if USE_CPU:
        model.to('cpu')

    # we will create an empty FAISS index with dimensionality determined by first batch
    index = None
    d = None
    total = len(chunks)
    print(f"Total chunks: {total}, Batch size: {batch_size}")

    for i in range(0, total, batch_size):
        batch_texts = chunks[i:i+batch_size]
        print(f"Embedding batch {i//batch_size + 1} / {((total-1)//batch_size)+1}  (items: {len(batch_texts)})")
        emb = model.encode(batch_texts, batch_size=len(batch_texts), convert_to_numpy=True, show_progress_bar=False)
        emb = emb.astype(np.float32)

        # normalize for cosine-sim via inner product
        faiss.normalize_L2(emb)

        if index is None:
            d = emb.shape[1]
            print("Embedding dim:", d)
            # IndexFlatIP for inner-product similarity (with normalized vectors = cosine)
            index = faiss.IndexFlatIP(d)

        index.add(emb)

    return index, model

def save_index(index, index_path=INDEX_PATH, meta=None, meta_path=META_PATH):
    print("Saving FAISS index to", index_path)
    faiss.write_index(index, index_path)
    if meta is not None:
        print("Saving meta to", meta_path)
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)

def main():
    chunks = load_chunks(CHUNKS_CSV)
    index, model = build_index(chunks)
    save_index(index, meta=chunks)
    print("Done. FAISS index created successfully.")

if __name__ == "__main__":
    main()
