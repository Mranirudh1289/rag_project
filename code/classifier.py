# classifier.py (fixed)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load dataset
print("Loading dataset...")
df = pd.read_csv("./data/newsgroups.csv")

# Clean text
df['text'] = df['text'].fillna("")

# Encode labels (if labels are already numeric this still works)
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['target'])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label_encoded'], test_size=0.2, random_state=42
)

print("Vectorizing text with TF-IDF...")
tfidf = TfidfVectorizer(max_features=50000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

print("Training Logistic Regression classifier...")
clf = LogisticRegression(max_iter=2000, n_jobs=-1)
clf.fit(X_train_vec, y_train)

print("Evaluating...")
y_pred = clf.predict(X_test_vec)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
# NOTE: do not pass numeric arrays to target_names; let sklearn show label indices
print(classification_report(y_test, y_pred))
