from sklearn.datasets import fetch_20newsgroups
import pandas as pd

print("Downloading dataset...")
data = fetch_20newsgroups(subset='all', remove=('headers','footers','quotes'))

df = pd.DataFrame({
    'text': data.data,
    'target': data.target
})

df.to_csv('./data/newsgroups.csv', index=False)
print("Dataset saved to data/newsgroups.csv")
