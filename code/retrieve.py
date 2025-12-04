# code/retrieve.py
import faiss, pickle
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

embedder = SentenceTransformer('all-MiniLM-L6-v2')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

index = faiss.read_index("./data/faiss.index")
with open("./data/chunk_texts.pkl","rb") as f:
    chunks = pickle.load(f)

def retrieve(query, topN=50, topk=5):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, topN)
    candidates = [chunks[i] for i in idxs[0]]
    pairs = [[query, c] for c in candidates]
    rerank_scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)
    return ranked[:topk]

if __name__ == "__main__":
    q = "computer graphics"
    out = retrieve(q, topN=50, topk=5)
    for i,(text,score) in enumerate(out,1):
        print(f"--- RANK {i} (score={score:.4f}) ---")
        print(text.replace("\n"," ")[:800] + "\n")

