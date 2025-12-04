import pandas as pd

def chunk_text(text, max_words=200):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i+max_words])
        chunks.append(chunk)
    return chunks

print("Loading dataset...")
df = pd.read_csv("./data/newsgroups.csv")

# FIX: Replace NaN values with empty string
df['text'] = df['text'].fillna("")

all_chunks = []

print("Chunking documents...")
for idx, row in df.iterrows():
    chunks = chunk_text(row['text'])
    for c in chunks:
        all_chunks.append(c)

pd.DataFrame({'chunk': all_chunks}).to_csv("./data/chunks.csv", index=False)
print("Chunks saved to data/chunks.csv")

