import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# 1. Load the exact same balanced 100,000-row Sentiment140 sample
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

# 3. Same 80/20 split (20,000 test tweets untouched until step 6)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

# 4. Pipeline using the winning parameters from hypertune_tfidf.py
pipe = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                max_features=150_000,
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=2.0,
                max_iter=1000,
                solver="lbfgs",
            ),
        ),
    ]
)

# 5. 5-fold StratifiedKFold CV on the 80,000 training rows only (no leakage)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
print("5-Fold CV Scores:", np.round(cv_scores, 4))
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 6. Refit on all 80,000 training rows and evaluate once on the 20,000 test rows
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(f"\nHeld-out Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

# 7. Save the trained pipeline for app.py
joblib.dump(pipe, "dataset/tfidf_logreg_tuned.joblib")
print("Saved tuned pipeline to dataset/tfidf_logreg_tuned.joblib")

