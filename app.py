import re
import joblib
import torch
import torch.nn as nn

LABELS = ("Negative", "Positive")
MAX_LEN = 42

url_re = re.compile(r"https?://\S+|www\.\S+")
mention_re = re.compile(r"@\w+")
space_re = re.compile(r"\s+")

def clean_text(text):
    text = str(text).lower()
    text = url_re.sub("", text)
    text = mention_re.sub("", text)
    text = text.replace("#", "")
    return space_re.sub(" ", text).strip()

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

tfidf_pipe = joblib.load("dataset/tfidf_logreg_tuned.joblib")
ckpt = torch.load("dataset/all_dl_models.pt", map_location="cpu", weights_only=False)
vocab = ckpt["vocab"]

def load_dl(model, state_key):
    model.load_state_dict(ckpt[state_key])
    model.eval()
    return model

dl_models = [
    (
        "ANN",
        load_dl(
            SentimentANN(ckpt["vocab_size"], ckpt["embed_dim"], ckpt["hidden_dim"], ckpt["num_classes"]),
            "ann_state",
        ),
    ),
    (
        "RNN",
        load_dl(
            SentimentRNN(ckpt["vocab_size"], ckpt["embed_dim"], ckpt["hidden_dim"], ckpt["num_classes"]),
            "rnn_state",
        ),
    ),
    (
        "LSTM",
        load_dl(
            SentimentLSTM(ckpt["vocab_size"], ckpt["embed_dim"], ckpt["hidden_dim"], ckpt["num_classes"]),
            "lstm_state",
        ),
    ),
]

def encode(text):
    tokens = [vocab.get(w, 1) for w in text.split()[:MAX_LEN]]
    tokens += [0] * (MAX_LEN - len(tokens))
    return torch.tensor([tokens], dtype=torch.long)

print("Type a tweet to classify (or 'q' to quit).")
while True:
    raw = input("\nTweet: ").strip()
    if raw.lower() in ("q", "quit", "exit"):
        break
    if not raw:
        continue

    cleaned = clean_text(raw)

    tfidf_probs = tfidf_pipe.predict_proba([cleaned])[0]
    tfidf_idx = int(tfidf_probs.argmax())
    print(f"Tuned TF-IDF + LogReg : {LABELS[tfidf_idx]} ({tfidf_probs[tfidf_idx] * 100:.1f}%)")

    x = encode(cleaned)
    with torch.no_grad():
        for name, model in dl_models:
            probs = torch.softmax(model(x), dim=1)[0]
            idx = int(probs.argmax())
            print(f"{name:<22}: {LABELS[idx]} ({probs[idx].item() * 100:.1f}%)")

