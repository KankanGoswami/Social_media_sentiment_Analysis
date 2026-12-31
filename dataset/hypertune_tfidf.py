import random
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# 1. Load the balanced 100,000-row Sentiment140 sample
cols = ["target", "id", "date", "flag", "user", "text"]
df = pd.read_csv(
    "dataset/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None,
    names=cols,
    usecols=["target", "text"],
)

df["label"] = df["target"].map({0: 0, 4: 1})
df = df.dropna(subset=["label"]).copy()
df["label"] = df["label"].astype(int)

df = (
    df.groupby("label", group_keys=False)
    .sample(n=50000, random_state=42)
    .reset_index(drop=True)
)

# 2. Clean tweet text
url_re = re.compile(r"https?://\S+|www\.\S+")
mention_re = re.compile(r"@\w+")
space_re = re.compile(r"\s+")

def clean_text(text):
    text = str(text).lower()
    text = url_re.sub("", text)
    text = mention_re.sub("", text)
    text = text.replace("#", "")
    return space_re.sub(" ", text).strip()

df["clean"] = df["text"].apply(clean_text)

# 3. Hold out 20,000 test tweets (untouched during tuning)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    df["clean"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

# 4. Split the 80,000 training rows into 64,000 sub-train and 16,000 validation
X_sub, X_val, y_sub, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full,
)

# 5. Test 15 random TF-IDF + LogisticRegression combinations
rng = random.Random(42)
max_features_choices = (50_000, 100_000, 150_000)
ngram_choices = ((1, 1), (1, 2), (1, 3))
min_df_choices = (1, 2, 3, 4)
c_choices = (0.25, 0.5, 1.0, 2.0, 4.0)

best_score = 0.0
best_params = None

for trial in range(1, 16):
    params = {
        "max_features": rng.choice(max_features_choices),
        "ngram_range": rng.choice(ngram_choices),
        "min_df": rng.choice(min_df_choices),
        "C": rng.choice(c_choices),
    }
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=params["max_features"],
                    ngram_range=params["ngram_range"],
                    min_df=params["min_df"],
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=params["C"],
                    max_iter=1000,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipe.fit(X_sub, y_sub)
    score = accuracy_score(y_val, pipe.predict(X_val))
    print(f"Trial {trial:02d}/15 | val_acc={score:.4f} | {params}", flush=True)

    if score > best_score:
        best_score = score
        best_params = params

print("\nBest Validation Accuracy:", round(best_score, 4))
print("Best Parameters:", best_params)