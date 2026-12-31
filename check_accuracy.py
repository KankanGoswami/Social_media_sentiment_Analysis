import re
import joblib
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# 1. Recreate the exact same 20,000-row Sentiment140 test split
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

_, X_test, _, y_test = train_test_split(
    df["clean"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

# 2. Evaluate the tuned TF-IDF + LogisticRegression pipeline
tfidf_pipe = joblib.load("dataset/tfidf_logreg_tuned.joblib")
tfidf_acc = accuracy_score(y_test, tfidf_pipe.predict(X_test))

# 3. Define matching 2-class ANN, RNN, and LSTM architectures
class SentimentANN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x).mean(dim=1)
        return self.fc2(self.relu(self.fc1(emb)))

class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled)

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled)

# 4. Load saved PyTorch checkpoint and encode test tweets with saved vocab
ckpt = torch.load("dataset/all_dl_models.pt", map_location="cpu", weights_only=False)
vocab = ckpt["vocab"]
vocab_size = ckpt["vocab_size"]
embed_dim = ckpt["embed_dim"]
hidden_dim = ckpt["hidden_dim"]
num_classes = ckpt["num_classes"]

MAX_LEN = 42

def encode(text):
    tokens = [vocab.get(w, 1) for w in text.split()[:MAX_LEN]]
    return tokens + [0] * (MAX_LEN - len(tokens))

x_tensor = torch.tensor([encode(t) for t in X_test], dtype=torch.long)
test_loader = DataLoader(TensorDataset(x_tensor), batch_size=256)

def eval_dl(model, state_key):
    model.load_state_dict(ckpt[state_key])
    model.eval()
    preds = []
    with torch.no_grad():
        for (xb,) in test_loader:
            preds.extend(model(xb).argmax(dim=1).tolist())
    return accuracy_score(y_test, preds)

ann_acc = eval_dl(SentimentANN(vocab_size, embed_dim, hidden_dim, num_classes), "ann_state")
rnn_acc = eval_dl(SentimentRNN(vocab_size, embed_dim, hidden_dim, num_classes), "rnn_state")
lstm_acc = eval_dl(SentimentLSTM(vocab_size, embed_dim, hidden_dim, num_classes), "lstm_state")

# 5. Print side-by-side comparison
results = [
    ("Tuned TF-IDF + LogReg", tfidf_acc),
    ("ANN", ann_acc),
    ("RNN", rnn_acc),
    ("LSTM", lstm_acc),
]
print("\n=== Sentiment140 Test Accuracy (20,000 tweets) ===")
for name, acc in sorted(results, key=lambda item: item[1], reverse=True):
    print(f"{name:<24}: {acc * 100:.2f}%")