# Social Media Sentiment Analysis

A Python machine learning and deep learning project that classifies social media posts by binary sentiment (negative and positive), comparing a tuned TF-IDF + Logistic Regression pipeline against PyTorch neural models (ANN, RNN, and LSTM).

## Project structure

'''text
Social_media_sentiment_Analysis/
├── dataset/
│ ├── main.py # TF-IDF + Logistic Regression training, hyperparameter tuning & CV
│ ├── dl_model.py # PyTorch SentimentANN, SentimentRNN, and SentimentLSTM training
│ └── all_dl_models.pt # Saved model weights and vocabulary
├── app.py # Sentiment prediction script
├── check_accuracy.py # Side-by-side accuracy comparison across DL models
└── .gitignore
'''
## Dataset

-**Sentiment140** (training.1600000.processed.noemoticon.csv): Used for binary sentiment classification (negative and positive). Keep the CSV locally inside dataset/ (excluded from Git via .gitignore because of file size).

## Models

-** TF-IDF + Logistic Regression (dataset/main.py): Classic baseline with tuned TF-IDF and classifier hyperparameters
-** SentimentANN (nn.Embedding, vocab_size=10000, embed_dim=64): Feedforward neural classifier
-** SentimentLSTM (vocab_size=10000, embed_dim=64, hidden_dim=64): Long Short-Term Memory classifier
-** SentimentRNN (vocab_size=10000, embed_dim=64, hidden_dim=64): Recurrent neural classifier

## Hyperparameter Tuning & Cross-Validation

- Tuned the TfidfVectorizer and LogisticRegression pipeline in dataset/main.py using automated hyperparameter search (RandomizedSearchCV / Optuna) rather than relying on default settings.
- Evaluated candidate configurations with cross-validation across multiple folds to select settings that generalize reliably before testing.


- ## Setup & Installation

```bash
git clone git@github.com:KankanGoswami/Social_media_sentiment_Analysis.git
cd Social_media_sentiment_Analysis
```

```bash
uv venv
uv add --active pandas torch scikit-learn datasets optuna
```

## Usage

```bash
python dataset/main.py
python dataset/dl_model.py
python check_accuracy.py
python app.py
```

## Planned Improvements

- Error analysis script (`error_analysis.py`) to inspect common misclassifications
- Bidirectional LSTM (`train_bilstm.py`) and Transformer-based (`train_transformer.py`) classifiers

