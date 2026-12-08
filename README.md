# Sentiment Analysis of Samsung Galaxy S25 Reddit Comments

An end-to-end NLP project: **collect** real user comments from Reddit, **auto-label** them with a pretrained transformer, then **compare 9 classical ML pipelines and a Bidirectional LSTM** for positive/negative sentiment classification.

> Course project for **EMAI-631 Natural Language Processing**, Professional Master in Artificial Intelligence, King Abdulaziz University (Spring 2025).

<p align="center"><img src="images/svm_tfidf_confusion_matrix.png" width="380"></p>

## Pipeline

```
Reddit API (PRAW) ──► 1,000 English comments from r/Android about "Galaxy S25"
        │
        ▼
Hugging Face sentiment model ──► positive / negative / neutral (confidence < 0.90 → neutral)
        │
        ▼
Preprocessing: strip HTML & non-letters → lowercase → tokenize → remove stopwords → lemmatize
        │
        ▼
Representations: Bag-of-Words · TF-IDF · Word2Vec
        │
        ▼
Models: Logistic Regression · SVM · Random Forest · Bidirectional LSTM
```

### 1. Data collection: [`src/collect_data.py`](src/collect_data.py)
Searches r/Android for `"Galaxy S25" OR "Samsung S25"`, takes up to 25 top-level comments per post, skips deleted comments, filters out non-English text by checking the share of non-ASCII characters, and handles API rate limits.

### 2. Auto-labeling: [`src/label_data.py`](src/label_data.py)
Uses a Hugging Face `sentiment-analysis` pipeline. Predictions below 90% confidence are marked *neutral* and left out. Result: 752 negative, 173 positive, 75 neutral.

### 3. Modeling: [`notebooks/sentiment_analysis.ipynb`](notebooks/sentiment_analysis.ipynb)
The positive class is upsampled to fix the 4:1 class imbalance. Then every combination of representation × classifier is trained and evaluated, along with a BiLSTM (Embedding 128 → BiLSTM 64 → Dropout 0.5 → Dense 64 → Softmax).

## Results

| Representation | Logistic Regression | SVM | Random Forest |
|---|---:|---:|---:|
| Bag-of-Words | 89.8% | 89.2% | 89.8% |
| TF-IDF | 89.8% | **97.1%** | 91.6% |
| Word2Vec | 48.0% | 48.0% | 96.7% |

**Bidirectional LSTM:** 82.7% accuracy (F1 0.84 negative / 0.81 positive)

**Takeaways**
- **TF-IDF + SVM** gave the best balance: 99.1% precision and 95.1% recall.
- **Word2Vec** trained on only ~1.5K short comments learns poor embeddings, so linear models fall to chance level. Random Forest can still split on individual embedding dimensions.
- The **LSTM** trails the classical models. With so little data, sparse lexical features beat learned embeddings.

### Honest caveats
- The positive class was upsampled **before** the train/test split, so duplicated comments can appear in both sets. This inflates the scores, especially for the 97% models. Upsampling only the training split would give a more realistic estimate.
- The labels come from a pretrained model, not human annotators. They include obvious mistakes on sarcastic comments (e.g. *"Thanks chatgpt"* labeled positive). Labeling a small human-checked test set would make the results more trustworthy.

## Project structure

```
galaxy-reviews-sentiment/
├── src/
│   ├── collect_data.py     # Reddit scraper (credentials via env vars)
│   └── label_data.py       # Transformer-based auto-labeling
├── notebooks/
│   └── sentiment_analysis.ipynb
├── data/                   # Not committed (see below)
├── images/
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
```

1. Create a Reddit "script" app at <https://www.reddit.com/prefs/apps> and export your credentials:
   ```bash
   export REDDIT_CLIENT_ID=... REDDIT_CLIENT_SECRET=... REDDIT_USERNAME=... REDDIT_PASSWORD=...
   ```
2. Collect and label the data:
   ```bash
   cd data && python ../src/collect_data.py && python ../src/label_data.py
   ```
3. Open `notebooks/sentiment_analysis.ipynb`.

> The raw Reddit comments are not included in this repository, in line with Reddit's data terms. The notebook keeps its outputs, so you can see all results without re-running it.

## Team

- **Abdullah Alharthi**
- Salman Alshareef
- Anwar Alghamdi
- Ali Asiri

## Tech stack

Python · PRAW · Hugging Face Transformers · NLTK · scikit-learn · Gensim · TensorFlow/Keras · pandas · Matplotlib · Seaborn
