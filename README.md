# 📝 FDP Day 3 — NLP End-to-End Project
## Tweet Hate Speech Detection using Natural Language Processing

---

## 🎯 What This Project Covers

### Session 1: NLP Fundamentals
- What is NLP + Real-world applications
- NLP Pipeline (complete factory walkthrough)
- Tokenization (word, sentence, character)
- Stop-word Removal
- Stemming (Porter Stemmer)
- Lemmatization (dictionary-based)
- Stemming vs Lemmatization comparison

### Session 2: Text Representation & NLP Models
- Why machines need numbers?
- Key Terminology: Corpus, Vocabulary, Embedding Space
- Bag of Words (BoW) — with live heatmap
- TF-IDF — with live heatmap + comparison with BoW
- Word Embeddings (conceptual + 2D scatter)
- Text Classification (Naive Bayes, Logistic Regression, SVM)
- Sentiment / Hate Speech Analysis
- Model Evaluation (Accuracy, F1, Confusion Matrix, Word Cloud)
- Live Predictor (enter any tweet, get real-time prediction!)

---

## 🗂️ Project Files

```
nlp_fdp_project/
│
├── app.py              ← Main Streamlit application (run this!)
├── tweet.csv           ← Dataset (31,962 labelled tweets)
├── requirements.txt    ← Python packages needed
└── README.md           ← This file
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the Streamlit app
```bash
streamlit run app.py
```

### Step 3 — Open in browser
The app will automatically open at:
```
http://localhost:8501
```

---

## ☁️ How to Deploy Online (Free)

### Option A: Streamlit Community Cloud (Recommended)
1. Create a free account at https://streamlit.io/cloud
2. Push this folder to a GitHub repository
3. Click "New app" → select your repo → set `app.py` as main file
4. Click "Deploy" — your app gets a public URL instantly!

### Option B: Hugging Face Spaces (Also Free)
1. Create account at https://huggingface.co/spaces
2. Create a new Space → select "Streamlit" as SDK
3. Upload all files → your app goes live!

### Option C: Railway / Render
1. Sign up at https://railway.app or https://render.com
2. Connect your GitHub repo
3. Set start command: `streamlit run app.py --server.port=$PORT`

---

## 📦 Dataset

- **Source:** Kaggle — Twitter Hate Speech Detection
- **Size:** 31,962 tweets
- **Labels:** 0 = Not Hate Speech | 1 = Hate Speech
- **Imbalance:** 93% not-hate vs 7% hate speech

---

## 🧠 Models Trained

| Vectorizer | Classifier | Notes |
|-----------|------------|-------|
| Bag of Words | Naive Bayes | Fast baseline |
| Bag of Words | Logistic Regression | Good performance |
| Bag of Words | SVM (Linear) | Strong for text |
| TF-IDF | Naive Bayes | Better than BoW+NB |
| TF-IDF | Logistic Regression | Usually best performer |
| TF-IDF | SVM (Linear) | Strong competitor |

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **NLP:** Custom pipeline (no NLTK data needed), NLTK Porter Stemmer
- **ML:** scikit-learn (CountVectorizer, TfidfVectorizer, MultinomialNB, LogisticRegression, LinearSVC)
- **Visualisation:** Matplotlib, Seaborn, WordCloud
- **Data:** Pandas, NumPy

---

## 📌 Note for Participants

This app is designed for **FDP Day 3 teaching purposes**.
All NLP steps are implemented from scratch (tokenization, stop-word removal, lemmatization)
so participants can see exactly how each algorithm works — no black boxes!

The PorterStemmer from NLTK is used (no data download required — it's entirely rule-based).

---

*FDP NLP Project | Day 3 | Built with ❤️ using Streamlit*
