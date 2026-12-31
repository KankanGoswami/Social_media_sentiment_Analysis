import re
from collections import Counter
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# 1. Load balanced 100,000-row Sentiment140 dataset (50,000 Negative, 50,000 Positive)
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

# 3. Stratified 80/20 split (80,000 train / 20,000 test)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

# 4. Build vocabulary on training data only
MAX_VOCAB = 10000
MAX_LEN = 42

word_counts = Counter(word for text in X_train for word in text.split())
vocab = {"<PAD>": 0, "<UNK>": 1}
for word, _ in word_counts.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)

def encode(text):
    tokens = [vocab.get(w, 1) for w in text.split()[:MAX_LEN]]
    return tokens + [0] * (MAX_LEN - len(tokens))

class TweetDataset(Dataset):
    def __init__(self, texts, labels):
        self.x = torch.tensor([encode(t) for t in texts], dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

train_loader = DataLoader(TweetDataset(X_train, y_train), batch_size=128, shuffle=True)
test_loader = DataLoader(TweetDataset(X_test, y_test), batch_size=256)

# 5. Define 2-class ANN, RNN, and LSTM models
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

# 6. Train and evaluate each model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab_size = len(vocab)

def train_and_eval(model, name, epochs=3):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        print(f"{name} - Epoch {epoch}/{epochs} done", flush=True)

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            out = model(xb.to(device)).argmax(dim=1).cpu().tolist()
            preds.extend(out)
            targets.extend(yb.tolist())

    print(f"\n--- {name} Classification Report ---")
    print(classification_report(targets, preds, target_names=["Negative", "Positive"]))
    return model

ann_model = train_and_eval(SentimentANN(vocab_size, num_classes=2), "ANN")
rnn_model = train_and_eval(SentimentRNN(vocab_size, num_classes=2), "RNN")
lstm_model = train_and_eval(SentimentLSTM(vocab_size, num_classes=2), "LSTM")

# 7. Save updated 2-class checkpoint
torch.save(
    {
        "ann_state": ann_model.state_dict(),
        "rnn_state": rnn_model.state_dict(),
        "lstm_state": lstm_model.state_dict(),
        "vocab": vocab,
        "vocab_size": vocab_size,
        "embed_dim": 64,
        "hidden_dim": 64,
        "num_classes": 2,
    },
    "dataset/all_dl_models.pt",
)
print("Saved 2-class models to dataset/all_dl_models.pt!")

