print("SOCIAL MEDIA SENTIMENT ANALYSIS")

print("Project Started Successfully!")

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load local Sentiment140 dataset
cols = ["target", "id", "date", "flag", "user", "text"]
df = pd.read_csv(
    "dataset/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None,
    names=cols,
    usecols=["target", "text"],
)

df = df[df["target"].isin([0, 4])].copy()
df["label"] = df["target"].map({0: 0, 4: 1})

# Balanced 100,000-row sample (50k Negative + 50k Positive) for fast runs
df = (
    df.groupby("label", group_keys=False)
    .sample(n=50_000, random_state=42)
    .reset_index(drop=True)
)
print("Dataset loaded! Total rows:", len(df))

# 2. Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

df["clean"] = df["text"].apply(clean_text)

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

# 4. TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train and evaluate
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred))

# 6. Test on sample tweet
sample = ["I really love how fast and helpful this app is!"]
pred = model.predict(vectorizer.transform([clean_text(sample[0])]))[0]
labels = {0: "Negative", 1: "Positive"}
print("Sample Prediction:", labels[pred])