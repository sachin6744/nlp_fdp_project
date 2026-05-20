"""
╔══════════════════════════════════════════════════════════════════╗
║   FDP DAY 3 — NLP End-to-End Project                            ║
║   Tweet Sentiment Analysis & NLP Pipeline                        ║
║   Built with Streamlit | Uses Real Tweet Dataset                 ║
╚══════════════════════════════════════════════════════════════════╝

How to run:
    streamlit run app.py

What this app covers:
    Session 1: NLP Fundamentals (What is NLP, Pipeline, Preprocessing)
    Session 2: Text Representation & Models (BoW, TF-IDF, Classification)
"""

# ── Standard Library ──────────────────────────────────────────────────────────
import re
import math
import string
import time
from collections import Counter

# ── Data & ML ─────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import Pipeline
from nltk.stem import PorterStemmer   # works without download

# ── Visualisation ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── WordCloud ─────────────────────────────────────────────────────────────────
try:
    from wordcloud import WordCloud
    WORDCLOUD_OK = True
except ImportError:
    WORDCLOUD_OK = False

# ── Streamlit ─────────────────────────────────────────────────────────────────
import streamlit as st

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="FDP Day 3 — NLP Project",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for better styling ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .concept-box {
        background: #f0f4ff; border-left: 5px solid #667eea;
        padding: 1rem 1.2rem; border-radius: 8px; margin: 0.8rem 0;
    }
    .analogy-box {
        background: #fff8e1; border-left: 5px solid #ffc107;
        padding: 1rem 1.2rem; border-radius: 8px; margin: 0.8rem 0;
    }
    .result-box {
        background: #e8f5e9; border-left: 5px solid #4caf50;
        padding: 1rem 1.2rem; border-radius: 8px; margin: 0.8rem 0;
    }
    .warn-box {
        background: #fce4ec; border-left: 5px solid #e91e63;
        padding: 1rem 1.2rem; border-radius: 8px; margin: 0.8rem 0;
    }
    .step-header {
        font-size: 1.1rem; font-weight: 700; color: #4a4a8a;
        border-bottom: 2px solid #667eea; padding-bottom: 4px;
    }
    .metric-card {
        background: white; border-radius: 10px;
        padding: 1rem; text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ── BUILT-IN NLP TOOLS (no NLTK data download required) ────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

# Comprehensive English stop-words list (117 words)
STOP_WORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
    'yourself','yourselves','he','him','his','himself','she','her','hers',
    'herself','it','its','itself','they','them','their','theirs','themselves',
    'what','which','who','whom','this','that','these','those','am','is','are',
    'was','were','be','been','being','have','has','had','having','do','does',
    'did','doing','a','an','the','and','but','if','or','because','as','until',
    'while','of','at','by','for','with','about','against','between','into',
    'through','during','before','after','above','below','to','from','up','down',
    'in','out','on','off','over','under','again','further','then','once','here',
    'there','when','where','why','how','all','both','each','few','more','most',
    'other','some','such','no','nor','not','only','own','same','so','than',
    'too','very','can','will','just','should','now','also','would','could',
    'may','might','shall','need','ought','used','get','got','us','im','dont',
    'cant','wont','isnt','wasnt','hasnt','hadnt','havent','rt','via','amp'
}

# Porter Stemmer (built-in NLTK component, no data download needed)
stemmer = PorterStemmer()

# Lemma dictionary for common irregular forms
LEMMA_DICT = {
    'running':'run','runs':'run','ran':'run','runner':'run',
    'loving':'love','loved':'love','loves':'love',
    'hating':'hate','hated':'hate','hates':'hate',
    'going':'go','went':'go','gone':'go','goes':'go',
    'saying':'say','said':'say','says':'say',
    'feeling':'feel','felt':'feel','feels':'feel',
    'thinking':'think','thought':'think','thinks':'think',
    'making':'make','made':'make','makes':'make',
    'taking':'take','took':'take','taken':'take','takes':'take',
    'coming':'come','came':'come','comes':'come',
    'getting':'get','got':'get','gotten':'get','gets':'get',
    'better':'good','best':'good','worse':'bad','worst':'bad',
    'happier':'happy','happiest':'happy','happily':'happy',
    'sadder':'sad','saddest':'sad','sadly':'sad',
    'angrier':'angry','angriest':'angry','angrily':'angry',
    'tweets':'tweet','tweeted':'tweet','tweeting':'tweet',
    'likes':'like','liked':'like','liking':'like',
    'hates':'hate','hating':'hate','hated':'hate',
    'follows':'follow','followed':'follow','following':'follow',
    'users':'user','people':'person','men':'man','women':'woman',
    'children':'child','lives':'life','leaves':'leaf',
    'mice':'mouse','geese':'goose','feet':'foot','teeth':'tooth',
}

def lemmatize_word(word):
    """Return the lemma (base form) of a word using dictionary + rules."""
    w = word.lower()
    if w in LEMMA_DICT:
        return LEMMA_DICT[w]
    for suffix, replacement, min_len in [
        ('ying','y',3), ('ing','',4), ('ied','y',3),
        ('ies','y',3),  ('ed','',4),  ('er','',4),
        ('ly','',4),    ('ness','',5),('ful','',5),
        ('less','',5),  ('es','',3),  ('s','',4),
    ]:
        if w.endswith(suffix) and len(w)-len(suffix) >= min_len:
            return w[: len(w)-len(suffix)] + replacement
    return w


# ═══════════════════════════════════════════════════════════════════════════════
# ── TEXT PREPROCESSING FUNCTIONS ────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def clean_tweet(text):
    text = str(text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

def tokenize(text):
    return re.findall('[a-z]+', text.lower())

def remove_stopwords(tokens):
    return [w for w in tokens if w not in STOP_WORDS and len(w) > 1]

def stem_tokens(tokens):
    return [stemmer.stem(w) for w in tokens]

def lemmatize_tokens(tokens):
    return [lemmatize_word(w) for w in tokens]

def full_pipeline(text, use_stemming=True):
    cleaned  = clean_tweet(text)
    tokens   = tokenize(cleaned)
    no_stop  = remove_stopwords(tokens)
    if use_stemming:
        final = stem_tokens(no_stop)
    else:
        final = lemmatize_tokens(no_stop)
    return ' '.join(final)


# ═══════════════════════════════════════════════════════════════════════════════
# ── DATA LOADING (cached so it only runs once) ──────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_data(sample_size=5000):
    """
    Load tweet dataset and apply preprocessing pipeline.
    Supports multiple CSV formats:
      - Davidson et al. (columns: count, hate_speech, offensive_language, neither, class, tweet)
      - Simple format   (columns: label, tweet)
      - Sentiment format(columns: sentiment, tweet)
    """
    # ── 1. Load CSV ──────────────────────────────────────────────────────────
    try:
        df = pd.read_csv('tweet.csv', encoding='latin-1')
    except FileNotFoundError:
        st.error("❌ `tweet.csv` not found. Make sure it is committed to your GitHub repo.")
        st.stop()

    # ── 2. Normalise column names (strip whitespace, lowercase) ──────────────
    df.columns = [c.strip().lower() for c in df.columns]

    # ── 3. Resolve label column ──────────────────────────────────────────────
    # Priority: 'label' → 'class' (Davidson) → 'sentiment' → positional fallback
    if 'label' not in df.columns:
        if 'class' in df.columns:
            # Davidson dataset: class 0 = hate speech, 1 = offensive, 2 = neither
            # Remap to binary: 0 = Not Hate, 1 = Hate Speech
            df['label'] = df['class'].apply(lambda x: 1 if int(x) == 0 else 0)
        elif 'sentiment' in df.columns:
            df = df.rename(columns={'sentiment': 'label'})
        else:
            # Last resort: assume second column is label
            df = df.rename(columns={df.columns[1]: 'label'})

    # ── 4. Resolve tweet column ──────────────────────────────────────────────
    if 'tweet' not in df.columns:
        # Try common alternative names
        for alt in ['text', 'tweets', 'content', 'message']:
            if alt in df.columns:
                df = df.rename(columns={alt: 'tweet'})
                break
        else:
            # Last resort: assume last column is the tweet text
            df = df.rename(columns={df.columns[-1]: 'tweet'})

    # ── 5. Final validation ───────────────────────────────────────────────────
    if 'label' not in df.columns or 'tweet' not in df.columns:
        st.error(
            f"Could not find 'label' and 'tweet' columns. "
            f"Columns found: {list(df.columns)}"
        )
        st.stop()

    # ── 6. Clean up ───────────────────────────────────────────────────────────
    df = df.dropna(subset=['tweet', 'label'])
    df['tweet'] = df['tweet'].astype(str)
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    # Keep only rows where label is 0 or 1
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)

    if len(df) == 0:
        st.error("No valid rows found after filtering labels to 0/1. Check your CSV.")
        st.stop()

    # ── 7. Stratified sample for speed ───────────────────────────────────────
    sampled_groups = []
    for label_val, group in df.groupby('label'):
        n = min(len(group), sample_size // 2)
        sampled_groups.append(group.sample(n, random_state=42))
    df = pd.concat(sampled_groups, ignore_index=True)

    # ── 8. Apply NLP pipeline ─────────────────────────────────────────────────
    df['cleaned']    = df['tweet'].apply(clean_tweet)
    df['tokens']     = df['cleaned'].apply(tokenize)
    df['no_stop']    = df['tokens'].apply(remove_stopwords)
    df['stemmed']    = df['no_stop'].apply(stem_tokens)
    df['lemmatized'] = df['no_stop'].apply(lemmatize_tokens)
    df['processed']  = df['tweet'].apply(lambda x: full_pipeline(x, use_stemming=True))

    # ── 9. Human-readable sentiment label ────────────────────────────────────
    df['sentiment'] = df['label'].map({0: 'Not Hate', 1: 'Hate Speech'})

    return df


@st.cache_resource(show_spinner=False)
def train_models(df):
    """Train BoW + TF-IDF versions of Naive Bayes, Logistic Regression, SVM."""
    X = df['processed']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    results = {}
    vectorizers = {
        'Bag of Words': CountVectorizer(max_features=5000, ngram_range=(1,2)),
        'TF-IDF'      : TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                                        sublinear_tf=True),
    }
    classifiers = {
        'Naive Bayes'         : MultinomialNB(alpha=0.5),
        'Logistic Regression' : LogisticRegression(max_iter=1000, C=1.0),
        'SVM (Linear)'        : LinearSVC(max_iter=2000, C=1.0),
    }
    for vec_name, vec in vectorizers.items():
        X_tr_vec = vec.fit_transform(X_train)
        X_te_vec = vec.transform(X_test)
        for clf_name, clf in classifiers.items():
            clf_copy = clf.__class__(**clf.get_params())
            clf_copy.fit(X_tr_vec, y_train)
            y_pred = clf_copy.predict(X_te_vec)
            key = f'{vec_name} + {clf_name}'
            results[key] = {
                'vectorizer' : vec,
                'classifier' : clf_copy,
                'accuracy'   : accuracy_score(y_test, y_pred),
                'f1'         : f1_score(y_test, y_pred, zero_division=0),
                'report'     : classification_report(y_test, y_pred,
                                   target_names=['Not Hate','Hate Speech'],
                                   zero_division=0),
                'cm'         : confusion_matrix(y_test, y_pred),
                'y_test'     : y_test.values,
                'y_pred'     : y_pred,
            }
    return results, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════════
# ── SIDEBAR NAVIGATION ───────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

st.sidebar.markdown("## 📚 FDP Day 3 — NLP Project")
st.sidebar.markdown("**Tweet Hate Speech Detection**")
st.sidebar.divider()

page = st.sidebar.radio("📌 Navigate to Section", [
    "🏠  Home & Dataset",
    "📖  Session 1: What is NLP?",
    "🔧  Session 1: NLP Pipeline",
    "✂️   Session 1: Text Preprocessing",
    "🔤  Session 2: Text Vectorization",
    "🤖  Session 2: Model Training",
    "📊  Session 2: Model Evaluation",
    "🔮  Live Predictor",
    "📋  Session Summary",
])

st.sidebar.divider()
st.sidebar.info("""
**Dataset:** 31,962 tweets  
**Task:** Hate Speech Detection  
**Labels:** Not Hate (0) | Hate Speech (1)  
**Models:** NB, LR, SVM  
**Vectorizers:** BoW, TF-IDF  
""")

# ═══════════════════════════════════════════════════════════════════════════════
# ── LOAD DATA ───────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

with st.spinner("📂 Loading and preprocessing tweet dataset..."):
    df = load_data(sample_size=5000)

with st.spinner("🤖 Training all models (NB + LR + SVM × BoW + TF-IDF)..."):
    model_results, X_test, y_test = train_models(df)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: HOME & DATASET
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🏠  Home & Dataset":
    st.markdown('<div class="main-title">📝 FDP Day 3 — NLP End-to-End Project</div>',
                unsafe_allow_html=True)
    st.markdown("### Tweet Hate Speech Detection using Natural Language Processing")
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📦 Total Tweets", f"{len(df):,}")
    with col2:
        st.metric("😊 Not Hate", f"{(df['label']==0).sum():,}")
    with col3:
        st.metric("⚠️ Hate Speech", f"{(df['label']==1).sum():,}")
    with col4:
        st.metric("📖 Vocabulary Size",
                  f"{len(set(w for toks in df['tokens'] for w in toks)):,}")

    st.divider()

    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.markdown("### 🗂️ Dataset Overview")
        st.markdown("""
<div class='concept-box'>
<b>What is this dataset?</b><br>
This is a real-world Twitter dataset with <b>31,962 tweets</b> labelled for hate speech.<br><br>
📌 <b>Label 0</b> = Not Hate Speech (normal tweet)<br>
📌 <b>Label 1</b> = Hate Speech tweet<br><br>
The dataset is <b>imbalanced</b>: 93% not-hate vs 7% hate speech.
This is typical of real-world NLP tasks — most social media content is not hateful.
</div>
""", unsafe_allow_html=True)

        st.markdown("**Sample Tweets from Dataset:**")
        sample_display = df[['tweet','sentiment']].sample(8, random_state=1).reset_index(drop=True)
        sample_display.columns = ['Tweet', 'Sentiment']
        st.dataframe(sample_display, use_container_width=True, height=280)

    with col_b:
        st.markdown("### 📊 Class Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(7, 4))
        counts = df['sentiment'].value_counts()
        colors_bar = ['#4caf50', '#f44336']
        axes[0].bar(counts.index, counts.values, color=colors_bar,
                    edgecolor='black', width=0.5)
        axes[0].set_title('Tweet Count by Class', fontweight='bold')
        axes[0].set_ylabel('Count')
        for i, v in enumerate(counts.values):
            axes[0].text(i, v + 10, str(v), ha='center', fontweight='bold')
        axes[0].grid(True, alpha=0.2, axis='y')
        axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                    colors=colors_bar, startangle=90,
                    wedgeprops={'edgecolor': 'white', 'linewidth': 2})
        axes[1].set_title('Proportion', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("""
<div class='analogy-box'>
⚠️ <b>Class Imbalance Problem:</b><br>
Only 7% of tweets are hate speech. If our model always predicts "Not Hate",
it gets 93% accuracy but completely fails at detecting hate speech!
This is why we use <b>F1-Score</b>, not just accuracy.
</div>
""", unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🗺️ What This App Covers")
    cols = st.columns(3)
    sessions = [
        ("📖 Session 1: Fundamentals",
         "- What is NLP?\n- Real-world applications\n- NLP Pipeline\n- Tokenization\n- Stop-word Removal\n- Stemming vs Lemmatization"),
        ("🔤 Session 2: Representation",
         "- Why numbers?\n- Corpus & Vocabulary\n- Bag of Words (BoW)\n- TF-IDF\n- Word Embeddings concept\n- Embedding Space"),
        ("🤖 Session 2: Models",
         "- Text Classification\n- Sentiment Analysis\n- Naive Bayes\n- Logistic Regression\n- SVM\n- Model Evaluation"),
    ]
    for col, (title, content) in zip(cols, sessions):
        with col:
            st.markdown(f"**{title}**")
            st.markdown(content)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: WHAT IS NLP?
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📖  Session 1: What is NLP?":
    st.title("📖 Session 1 — What is NLP?")
    st.divider()

    st.markdown("""
<div class='concept-box'>
<h4>🧠 Natural Language Processing (NLP)</h4>
<b>Definition:</b> NLP is a branch of Artificial Intelligence that gives computers
the ability to <b>read, understand, and generate human language</b>.<br><br>
<b>Simple words:</b> Teaching machines to understand the way humans talk and write.
</div>

<div class='analogy-box'>
🌉 <b>Bridge Analogy:</b><br>
Human language is messy — full of slang, typos, sarcasm, and context.<br>
Computers understand only numbers (0s and 1s).<br>
<b>NLP is the bridge</b> that translates human language into something computers can process.
</div>
""", unsafe_allow_html=True)

    st.markdown("### 🌍 Real-World NLP Applications")
    apps = {
        "📧 Spam / Hate Speech Detection": "Gmail filtering | Twitter hate detection | Fraud SMS alerts",
        "🌐 Machine Translation":          "Google Translate | DeepL | YouTube auto-subtitles",
        "😊 Sentiment Analysis":           "Amazon reviews | Twitter mood | Customer feedback",
        "🎙️ Virtual Assistants":           "Siri | Alexa | Google Assistant | Cortana",
        "📋 Text Summarisation":           "News summaries | Research abstracts | Legal docs",
        "🏥 Healthcare NLP":               "Medical records | Drug interaction | Clinical notes",
        "🔍 Search Engines":               "Google semantic search | Autocomplete | Ranking",
        "🤖 Chatbots & LLMs":             "ChatGPT | Claude | Gemini | Customer support bots",
    }
    col1, col2 = st.columns(2)
    items = list(apps.items())
    for i, (app, example) in enumerate(items):
        col = col1 if i % 2 == 0 else col2
        with col:
            st.markdown(f"**{app}**")
            st.caption(example)

    st.divider()
    st.markdown("### 🐦 Our Project: Why Hate Speech Detection Matters?")
    st.markdown("""
<div class='concept-box'>
Twitter has <b>500 million tweets per day</b>. Manually reviewing them for hate speech
is impossible. NLP models can automatically scan all tweets and flag problematic content.<br><br>
This project builds such a system — classifying tweets as <b>Hate Speech</b> or <b>Not Hate Speech</b>
using the techniques learned in this session.
</div>
""", unsafe_allow_html=True)

    st.markdown("### ❓ Why is NLP Hard? — Word Ambiguity Problem")
    examples = [
        ("bank", "I went to the **bank** to deposit money.", "Financial institution 🏦"),
        ("bank", "We sat on the river **bank**.", "River edge 🌊"),
        ("love", "I **love** this tweet!", "Positive emotion ❤️"),
        ("love", "There is no **love** in this hateful comment.", "Absence of love 💔"),
    ]
    col_a, col_b, col_c = st.columns([1,2,1.5])
    with col_a: st.markdown("**Word**")
    with col_b: st.markdown("**Sentence**")
    with col_c: st.markdown("**Meaning**")
    for word, sent, meaning in examples:
        with col_a: st.write(f"`{word}`")
        with col_b: st.markdown(sent)
        with col_c: st.write(meaning)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: NLP PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔧  Session 1: NLP Pipeline":
    st.title("🔧 Session 1 — The NLP Pipeline")
    st.divider()

    st.markdown("""
<div class='concept-box'>
<h4>🏭 What is an NLP Pipeline?</h4>
A pipeline is a <b>series of steps</b> that transform raw, messy text into clean,
machine-readable format — like a factory assembly line.<br><br>
Each step feeds its output into the next step.
</div>

<div class='analogy-box'>
🌾 <b>Sugarcane Factory Analogy:</b><br>
Raw sugarcane → Crush → Extract juice → Filter → Boil → Crystallise → Package = Sugar<br>
Raw text → Clean → Tokenize → Remove noise → Normalise → Vectorize → Train model = Prediction
</div>
""", unsafe_allow_html=True)

    st.markdown("### 🔬 Live Pipeline Demo — Enter Any Tweet!")
    user_input = st.text_area("Enter a tweet to trace through the pipeline:",
                               value="@user I HATE this!!! The govt is doing nothing about it #angry 😡",
                               height=80)

    if user_input.strip():
        st.markdown("---")
        st.markdown("### 📋 Pipeline Trace — Step by Step")

        with st.expander("🟢 Step 1: Raw Input", expanded=True):
            st.code(user_input)
            st.caption("This is the raw tweet exactly as it appears on Twitter.")

        with st.expander("🟡 Step 2: Text Cleaning", expanded=True):
            cleaned = clean_tweet(user_input)
            st.code(cleaned)
            st.markdown("""
            **What was removed:**
            - `@user` → @mentions removed
            - `http...` → URLs removed
            - `#angry` → # symbol removed (word kept)
            - `!!!` → Punctuation removed
            - `😡` → Emoji removed
            - Converted to **lowercase**
            """)

        with st.expander("🟠 Step 3: Tokenization", expanded=True):
            tokens = tokenize(cleaned)
            st.write(tokens)
            st.caption(f"Split into **{len(tokens)} tokens** (individual words)")
            st.info("💡 Tokenization = splitting text into individual word pieces.")

        with st.expander("🔵 Step 4: Stop-Word Removal", expanded=True):
            no_stop = remove_stopwords(tokens)
            removed = [w for w in tokens if w not in no_stop]
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Before (with stop words):**")
                st.write(tokens)
            with col2:
                st.markdown("**After (stop words removed):**")
                st.write(no_stop)
            st.error(f"🚫 Stop words removed: `{removed}` — these carry no topic information")
            reduction = (1 - len(no_stop)/max(len(tokens),1)) * 100
            st.success(f"✅ Reduced from {len(tokens)} → {len(no_stop)} tokens ({reduction:.0f}% reduction)")

        with st.expander("🟣 Step 5a: Stemming (Porter Stemmer)", expanded=True):
            stemmed = stem_tokens(no_stop)
            comparison = pd.DataFrame({'Before': no_stop, 'After Stemming': stemmed})
            st.dataframe(comparison.T, use_container_width=True)
            st.warning("⚠️ Stemming is fast but may produce non-real words (e.g., 'gover' not 'govern').")

        with st.expander("🟤 Step 5b: Lemmatization (Dictionary-based)", expanded=True):
            lemmas = lemmatize_tokens(no_stop)
            comparison2 = pd.DataFrame({'Before': no_stop, 'After Lemmatization': lemmas})
            st.dataframe(comparison2.T, use_container_width=True)
            st.success("✅ Lemmatization always produces real dictionary words.")

        st.markdown("### ✅ Pipeline Summary")
        cols = st.columns(5)
        labels = ["Raw", "Cleaned", "Tokens", "No Stops", "Final"]
        values = [user_input[:30]+'...', cleaned[:30]+'...', str(len(tokens)),
                  str(len(no_stop)), ' '.join(stemmed[:5])+'...']
        for c, l, v in zip(cols, labels, values):
            with c:
                st.metric(l, v)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: TEXT PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "✂️   Session 1: Text Preprocessing":
    st.title("✂️ Session 1 — Text Preprocessing in Depth")
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔤 Tokenization", "🚫 Stop Words", "✂️ Stemming", "📚 Lemmatization"
    ])

    with tab1:
        st.markdown("## 🔤 Tokenization")
        st.markdown("""
<div class='concept-box'>
<b>Definition:</b> Splitting text into individual units called tokens.<br>
A token is usually a word, but can also be a sentence, character, or sub-word.<br><br>
<b>Lego Analogy:</b> Breaking a sentence strip into individual Lego blocks — one word per block.
</div>
""", unsafe_allow_html=True)

        sample = st.text_input("Try tokenization on any text:",
                                value="NLP is amazing! Transformers changed AI forever.")
        if sample:
            wt = tokenize(sample)
            st.markdown(f"**Word Tokens ({len(wt)}):**")
            st.write(wt)

        st.markdown("### 📊 Dataset-Wide Tokenization Stats")
        all_tokens = [w for toks in df['tokens'] for w in toks]
        freq = Counter(all_tokens)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Tokens",     f"{len(all_tokens):,}")
        col2.metric("Unique Vocabulary",f"{len(freq):,}")
        col3.metric("Avg Tokens/Tweet", f"{np.mean([len(t) for t in df['tokens']]):.1f}")

        st.markdown("**Top 20 Most Frequent Words:**")
        top20 = freq.most_common(20)
        fig, ax = plt.subplots(figsize=(12, 4))
        words_, counts_ = zip(*top20)
        ax.bar(words_, counts_, color='steelblue', edgecolor='black')
        ax.set_title("Top 20 Most Frequent Tokens in Tweets", fontweight='bold')
        ax.set_ylabel("Frequency")
        ax.tick_params(axis='x', rotation=40)
        ax.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab2:
        st.markdown("## 🚫 Stop-Word Removal")
        st.markdown("""
<div class='concept-box'>
<b>Stop words</b> are very common words that carry little meaning:<br>
<i>the, is, a, an, and, or, in, on, at, to, I, we, they...</i><br><br>
They appear in <b>every</b> document, so they don't help distinguish topics.
Removing them reduces vocabulary by 30–50%.
</div>
<div class='analogy-box'>
📰 <b>Newspaper Analogy:</b><br>
Full: "The Prime Minister of India has visited the new hospital in Delhi"<br>
After stop-word removal: "Prime Minister India visited new hospital Delhi"<br>
The meaning is <b>completely preserved</b>!
</div>
""", unsafe_allow_html=True)

        st.markdown(f"**Our Stop-Word List ({len(STOP_WORDS)} words):**")
        sw_display = sorted(list(STOP_WORDS))
        st.write(', '.join([f'`{w}`' for w in sw_display[:40]]) + '...')

        before = [len(t) for t in df['tokens']]
        after  = [len(t) for t in df['no_stop']]
        avg_before = np.mean(before)
        avg_after  = np.mean(after)

        col1, col2, col3 = st.columns(3)
        col1.metric("Avg tokens before", f"{avg_before:.1f}")
        col2.metric("Avg tokens after",  f"{avg_after:.1f}")
        col3.metric("Avg reduction",     f"{(1-avg_after/avg_before)*100:.0f}%")

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(before, bins=30, alpha=0.6, color='#e74c3c', label='Before (with stop words)', edgecolor='white')
        ax.hist(after,  bins=30, alpha=0.6, color='#27ae60', label='After (stop words removed)', edgecolor='white')
        ax.set_title("Distribution of Token Count per Tweet", fontweight='bold')
        ax.set_xlabel("Number of tokens per tweet")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab3:
        st.markdown("## ✂️ Stemming")
        st.markdown("""
<div class='concept-box'>
<b>Stemming</b> cuts words to their root by removing suffixes.<br>
<b>Algorithm:</b> Porter Stemmer (1980) — rule-based, very fast.<br>
<b>Output:</b> May not be a real dictionary word.
</div>
<div class='analogy-box'>
✂️ <b>Scissors Analogy:</b><br>
Like using scissors to chop the end off a word — fast but rough.<br>
"studying" → "studi" (not a real word, but that's okay for machines!)
</div>
""", unsafe_allow_html=True)

        test_words = ['running','studying','beautiful','connection','government',
                      'hating','loving','amazing','processed','transformers',
                      'national','happiness','intelligence','tweets']
        stem_data = pd.DataFrame({
            'Original': test_words,
            'Stemmed' : [stemmer.stem(w) for w in test_words],
            'Real word?': ['✅ Yes' if stemmer.stem(w) in ['run','studi','beauti',
                'connect','govern','hate','love','amaz','process','transform',
                'nation','happi','intellig','tweet'] else '⚠️ Modified'
                for w in test_words]
        })
        st.dataframe(stem_data, use_container_width=True, height=300)
        st.info("💡 Stemming is FAST (rule-based) but may produce non-real words.")

    with tab4:
        st.markdown("## 📚 Lemmatization vs Stemming — Complete Comparison")
        st.markdown("""
<div class='concept-box'>
<b>Lemmatization</b> finds the proper dictionary base form (lemma) of a word.<br>
It uses a dictionary + grammar rules → <b>always produces a real word</b>.
</div>
""", unsafe_allow_html=True)

        compare_words = ['running','studied','better','mice','hating','loving',
                         'tweets','processing','feelings','happily','worse']
        compare_df = pd.DataFrame({
            'Word'          : compare_words,
            'Stemmed'       : [stemmer.stem(w) for w in compare_words],
            'Lemmatized'    : [lemmatize_word(w) for w in compare_words],
            'Same result?'  : ['✅' if stemmer.stem(w)==lemmatize_word(w)
                               else '❌ Different' for w in compare_words]
        })
        st.dataframe(compare_df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
**✂️ Stemming:**
- ✅ Very fast
- ✅ Simple rules
- ❌ May not be real word
- ❌ No grammar knowledge
- Best for: search engines, large-scale IR
""")
        with col2:
            st.markdown("""
**📚 Lemmatization:**
- ✅ Always real word
- ✅ Uses grammar
- ✅ More accurate
- ❌ Slightly slower
- Best for: chatbots, sentiment analysis
""")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5: TEXT VECTORIZATION
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔤  Session 2: Text Vectorization":
    st.title("🔤 Session 2 — Text Vectorization")
    st.divider()

    st.markdown("""
<div class='concept-box'>
<h4>🔢 Why Do Machines Need Numbers?</h4>
Every ML algorithm needs <b>numbers</b> as input — there are no exceptions.<br>
"I love NLP" cannot be fed into a model directly. We must convert it to numbers first.<br><br>
This conversion is called <b>Text Vectorization</b> or <b>Text Representation</b>.
</div>
<div class='analogy-box'>
🎹 <b>Piano Analogy:</b><br>
A pianist reads music notation. Give them a raw audio recording — they can't play it directly.
You need to convert it to sheet music (numbers on a staff = vectorized representation).
Computers are the same — they need text converted to their "sheet music" (numbers).
</div>
""", unsafe_allow_html=True)

    st.markdown("### 📖 Key Terminology")
    col1, col2, col3 = st.columns(3)
    with col1:
        all_tokens_flat = [w for toks in df['tokens'] for w in toks]
        vocab_size = len(set(all_tokens_flat))
        st.markdown("""
**📚 Corpus**
> The complete collection of all documents in your dataset.
> *Our corpus = 5,000 tweets sampled from the dataset.*
""")
        st.metric("Corpus Size", f"{len(df):,} tweets")

    with col2:
        st.markdown("""
**📖 Vocabulary**
> The set of ALL unique words across the entire corpus.
> *Vocabulary size = how many distinct words the model knows.*
""")
        st.metric("Vocabulary Size", f"{vocab_size:,} words")

    with col3:
        st.markdown("""
**🗺️ Embedding Space**
> A geometric space where words are represented as points (vectors).
> Similar words are placed close together.
> *\"hate\" and \"angry\" are close; \"hate\" and \"happy\" are far apart.*
""")
        st.metric("Typical Embedding Dim", "50 – 300")

    st.divider()

    tab1, tab2, tab3 = st.tabs(["🎒 Bag of Words", "📊 TF-IDF", "🗺️ Word Embeddings"])

    with tab1:
        st.markdown("## 🎒 Bag of Words (BoW)")
        st.markdown("""
<div class='concept-box'>
<b>Bag of Words</b> is the simplest text vectorization method.<br><br>
<b>Steps:</b><br>
1. Build a vocabulary from all unique words in the corpus<br>
2. For each document, create a vector with one slot per vocabulary word<br>
3. Fill each slot with the <b>count</b> of that word in the document<br><br>
<b>Bag Analogy 🎒:</b> Tear the sentence into individual words, throw them in a bag.
You lose the ORDER but know which words and how many times each appeared.
</div>
""", unsafe_allow_html=True)

        sample_tweets = df.sample(4, random_state=10)['tweet'].tolist()
        st.markdown("**Live BoW on 4 Real Tweets:**")

        bow_demo = CountVectorizer(max_features=12, stop_words='english')
        bow_matrix = bow_demo.fit_transform(sample_tweets).toarray()
        feat_names = bow_demo.get_feature_names_out()

        bow_df = pd.DataFrame(bow_matrix, columns=feat_names,
                               index=[f"Tweet {i+1}" for i in range(len(sample_tweets))])
        st.dataframe(bow_df, use_container_width=True)

        for i, t in enumerate(sample_tweets):
            st.caption(f"Tweet {i+1}: {t[:100]}...")

        st.markdown("**BoW Matrix Heatmap:**")
        fig, ax = plt.subplots(figsize=(11, 3.5))
        sns.heatmap(bow_df, annot=True, fmt='d', cmap='Blues',
                    cbar_kws={'label': 'Word Count'}, ax=ax)
        ax.set_title("Bag of Words Matrix (rows=tweets, cols=words, values=count)",
                     fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.warning("⚠️ **BoW Limitation:** Word order is ignored! "
                   "\"Dog bites man\" and \"Man bites dog\" are IDENTICAL to BoW.")

    with tab2:
        st.markdown("## 📊 TF-IDF")
        st.markdown("""
<div class='concept-box'>
<b>TF-IDF = Term Frequency × Inverse Document Frequency</b><br><br>
<b>TF:</b> How often does this word appear in THIS tweet?<br>
<b>IDF:</b> How rare is this word across ALL tweets?<br><br>
<b>Key insight:</b> Rare words (appear in few tweets) are more informative → higher score.<br>
Common words (appear in all tweets) are less informative → lower score.
</div>
<div class='analogy-box'>
🏅 <b>Rarity Bonus Analogy:</b><br>
The word "the" appears in every tweet → very low IDF (no information value).<br>
The word "genocide" appears in very few tweets → very high IDF (very informative).<br>
TF-IDF automatically gives "genocide" more weight — exactly what hate speech detection needs!
</div>
""", unsafe_allow_html=True)

        tfidf_demo = TfidfVectorizer(max_features=12, stop_words='english')
        tfidf_matrix = tfidf_demo.fit_transform(sample_tweets).toarray()
        tfidf_feat = tfidf_demo.get_feature_names_out()

        tfidf_df = pd.DataFrame(tfidf_matrix.round(3), columns=tfidf_feat,
                                 index=[f"Tweet {i+1}" for i in range(4)])
        st.markdown("**TF-IDF Matrix (same 4 tweets):**")
        st.dataframe(tfidf_df, use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        sns.heatmap(bow_df,   annot=True, fmt='d',    cmap='Blues', ax=axes[0],
                    cbar_kws={'label': 'Count'})
        axes[0].set_title("Bag of Words", fontweight='bold')
        sns.heatmap(tfidf_df, annot=True, fmt='.2f',  cmap='YlOrRd', ax=axes[1],
                    cbar_kws={'label': 'TF-IDF Score'})
        axes[1].set_title("TF-IDF (smart weighting)", fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.success("✅ TF-IDF almost always outperforms plain BoW for classification tasks.")

    with tab3:
        st.markdown("## 🗺️ Word Embeddings (Conceptual)")
        st.markdown("""
<div class='concept-box'>
<b>Word Embeddings</b> represent each word as a dense vector of real numbers (50–300 dims).<br><br>
Unlike BoW/TF-IDF, embeddings capture <b>semantic meaning</b>:<br>
• "hate" and "anger" → close in the embedding space (similar meaning)<br>
• "hate" and "happy" → far apart (opposite meaning)<br>
• Word arithmetic: king − man + woman ≈ queen
</div>
""", unsafe_allow_html=True)

        st.markdown("**Simulated 2D Word Embedding Space (Tweet vocabulary):**")
        word_positions = {
            'hate':    (7.5, 7.2), 'anger':   (7.8, 7.8), 'rage':     (8.2, 7.0),
            'violent': (7.2, 8.0), 'disgust': (8.5, 8.2), 'awful':    (7.0, 7.5),
            'love':    (2.2, 2.5), 'happy':   (2.5, 2.0), 'amazing':  (2.0, 3.0),
            'great':   (1.8, 2.8), 'joy':     (2.8, 2.2), 'wonderful':(1.5, 2.0),
            'tweet':   (5.0, 5.0), 'follow':  (5.5, 5.5), 'user':     (4.5, 5.2),
            'like':    (5.0, 4.5), 'share':   (5.8, 4.8), 'post':     (4.5, 5.8),
        }
        cluster_colors = {
            'hate':'#e74c3c','anger':'#e74c3c','rage':'#e74c3c',
            'violent':'#e74c3c','disgust':'#e74c3c','awful':'#e74c3c',
            'love':'#27ae60','happy':'#27ae60','amazing':'#27ae60',
            'great':'#27ae60','joy':'#27ae60','wonderful':'#27ae60',
            'tweet':'#3498db','follow':'#3498db','user':'#3498db',
            'like':'#3498db','share':'#3498db','post':'#3498db',
        }
        fig, ax = plt.subplots(figsize=(9, 6))
        for word, (x, y) in word_positions.items():
            color = cluster_colors[word]
            ax.scatter(x, y, s=120, color=color, zorder=5, edgecolors='black', lw=0.8)
            ax.text(x+0.1, y+0.1, word, fontsize=11, color=color, fontweight='bold')

        legend_handles = [
            mpatches.Patch(color='#e74c3c', label='Negative / Hate cluster'),
            mpatches.Patch(color='#27ae60', label='Positive cluster'),
            mpatches.Patch(color='#3498db', label='Twitter / Social cluster'),
        ]
        ax.legend(handles=legend_handles, fontsize=10, loc='lower right')
        ax.set_title("Word Embedding Space — Similar words cluster together!",
                     fontweight='bold')
        ax.set_xlabel("Dimension 1"); ax.set_ylabel("Dimension 2")
        ax.grid(True, alpha=0.2)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown("""
| Method | Vector Size | Word Order | Synonyms | Best For |
|--------|------------|-----------|----------|----------|
| **Bag of Words** | Vocab size (~50K) | ❌ Ignored | ❌ No | Quick baseline |
| **TF-IDF** | Vocab size (~50K) | ❌ Ignored | ❌ No | Classification, Search |
| **Word2Vec / GloVe** | 50–300 (dense) | ❌ Ignored | ✅ Yes | Semantic tasks |
| **BERT / GPT** | 768–1024 (dense) | ✅ Yes | ✅ Yes | State-of-the-art NLP |
""")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6: MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🤖  Session 2: Model Training":
    st.title("🤖 Session 2 — Text Classification & Model Training")
    st.divider()

    st.markdown("""
<div class='concept-box'>
<h4>📬 Text Classification</h4>
<b>Text Classification</b> = assigning a category label to a piece of text.<br><br>
Our task: Given a tweet → predict if it is <b>Hate Speech</b> or <b>Not Hate Speech</b><br><br>
<b>Pipeline:</b> Tweet → Preprocess → Vectorize (BoW/TF-IDF) → Classifier → Label
</div>
""", unsafe_allow_html=True)

    st.markdown("### 🏋️ Training Pipeline Explained")
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.markdown("""
**Step 1: Split Data**
- 80% training set (4,000 tweets)
- 20% test set (1,000 tweets)
- Stratified split (keeps class ratio)

**Step 2: Vectorize**
- Convert processed tweets to numbers
- Option A: Bag of Words
- Option B: TF-IDF

**Step 3: Train Classifier**
- Naive Bayes: probability-based
- Logistic Regression: linear boundary
- SVM: maximum margin separator

**Step 4: Evaluate**
- Accuracy, F1-Score
- Confusion Matrix
- Classification Report
""")
    with col2:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.barh(['Test Set (20%)', 'Training Set (80%)'],
                [int(len(df)*0.2), int(len(df)*0.8)],
                color=['#e74c3c', '#27ae60'], edgecolor='black')
        ax.set_title("Train-Test Split", fontweight='bold')
        ax.set_xlabel("Number of Tweets")
        for i, v in enumerate([int(len(df)*0.2), int(len(df)*0.8)]):
            ax.text(v+10, i, f'{v:,}', va='center', fontweight='bold')
        ax.grid(True, alpha=0.2, axis='x')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.divider()
    st.markdown("### 🤖 All 6 Models — Results")

    rows = []
    for key, res in model_results.items():
        vec, clf = key.split(' + ')
        rows.append({
            'Vectorizer'  : vec,
            'Classifier'  : clf,
            'Accuracy'    : f"{res['accuracy']*100:.2f}%",
            'F1-Score'    : f"{res['f1']:.4f}",
            'Acc (num)'   : res['accuracy'],
            'F1 (num)'    : res['f1'],
        })

    results_df = pd.DataFrame(rows).sort_values('F1 (num)', ascending=False)
    best_row = results_df.iloc[0]

    st.success(f"🏆 Best Model: **{best_row['Vectorizer']} + {best_row['Classifier']}** "
               f"| Accuracy: {best_row['Accuracy']} | F1: {best_row['F1-Score']}")

    display_df = results_df[['Vectorizer','Classifier','Accuracy','F1-Score']].reset_index(drop=True)
    st.dataframe(display_df, use_container_width=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    model_labels = [f"{r['Vectorizer']}\n+{r['Classifier']}" for _, r in results_df.iterrows()]
    acc_vals = results_df['Acc (num)'].values * 100
    f1_vals  = results_df['F1 (num)'].values

    colors_m = ['#f39c12' if i == 0 else '#3498db' for i in range(len(results_df))]
    axes[0].barh(model_labels, acc_vals, color=colors_m, edgecolor='black')
    axes[0].set_title("Accuracy Comparison", fontweight='bold')
    axes[0].set_xlabel("Accuracy (%)")
    axes[0].set_xlim(50, 102)
    for i, v in enumerate(acc_vals):
        axes[0].text(v+0.2, i, f'{v:.1f}%', va='center', fontweight='bold', fontsize=9)

    axes[1].barh(model_labels, f1_vals, color=colors_m, edgecolor='black')
    axes[1].set_title("F1-Score Comparison (Key Metric for Imbalanced Data)",
                       fontweight='bold')
    axes[1].set_xlabel("F1-Score")
    axes[1].set_xlim(0, 1.05)
    for i, v in enumerate(f1_vals):
        axes[1].text(v+0.005, i, f'{v:.3f}', va='center', fontweight='bold', fontsize=9)

    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("""
<div class='analogy-box'>
💡 <b>Why F1-Score matters more than Accuracy for our dataset?</b><br>
Our dataset has 93% "Not Hate" and 7% "Hate Speech".<br>
A model that always predicts "Not Hate" gets <b>93% accuracy</b> — but it catches ZERO hate tweets!<br>
<b>F1-Score penalises</b> this behaviour. Higher F1 = better at actually detecting hate speech.
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 7: MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📊  Session 2: Model Evaluation":
    st.title("📊 Session 2 — Model Evaluation in Depth")
    st.divider()

    model_key = st.selectbox("Select model to inspect:",
                              list(model_results.keys()),
                              index=0)
    res = model_results[model_key]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy",    f"{res['accuracy']*100:.2f}%")
    col2.metric("F1-Score",    f"{res['f1']:.4f}")
    col3.metric("Model",       model_key.split(' + ')[1])
    col4.metric("Vectorizer",  model_key.split(' + ')[0])

    st.divider()
    col_a, col_b = st.columns([1, 1.2])

    with col_a:
        st.markdown("### 🔲 Confusion Matrix")
        st.markdown("""
<div class='concept-box'>
The confusion matrix shows exactly where the model gets things right and wrong:<br>
• <b>True Positive (TP):</b> Correctly predicted Hate Speech<br>
• <b>True Negative (TN):</b> Correctly predicted Not Hate<br>
• <b>False Positive (FP):</b> Predicted Hate, actually Not Hate (False alarm)<br>
• <b>False Negative (FN):</b> Predicted Not Hate, actually Hate (Missed!)
</div>
""", unsafe_allow_html=True)
        cm = res['cm']
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Not Hate', 'Hate Speech'],
                    yticklabels=['Not Hate', 'Hate Speech'],
                    annot_kws={'size': 14, 'weight': 'bold'})
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("Actual Label", fontsize=12)
        ax.set_title(f"Confusion Matrix\n{model_key}", fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        tn, fp, fn, tp = cm.ravel()
        st.markdown(f"""
| Cell | Value | Meaning |
|------|-------|---------|
| TN | **{tn}** | Correctly said Not Hate |
| FP | **{fp}** | False alarm (Not Hate predicted as Hate) |
| FN | **{fn}** | Missed hate tweets ⚠️ |
| TP | **{tp}** | Correctly caught Hate Speech ✅ |
""")

    with col_b:
        st.markdown("### 📋 Classification Report")
        st.code(res['report'])

        st.markdown("### 📊 Precision, Recall & F1 Explained")
        st.markdown("""
<div class='concept-box'>
<b>Precision:</b> Of all tweets predicted as Hate, how many were actually Hate?<br>
→ Precision = TP / (TP + FP)<br><br>
<b>Recall:</b> Of all actual Hate tweets, how many did we catch?<br>
→ Recall = TP / (TP + FN)<br><br>
<b>F1-Score:</b> Harmonic mean of Precision and Recall<br>
→ F1 = 2 × (Precision × Recall) / (Precision + Recall)
</div>
""", unsafe_allow_html=True)

        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1        = 2 * precision * recall / max(precision + recall, 1e-9)

        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        metrics = ['Precision', 'Recall', 'F1-Score']
        values  = [precision, recall, f1]
        colors_m = ['#3498db', '#e74c3c', '#f39c12']
        bars = ax2.bar(metrics, values, color=colors_m, edgecolor='black', width=0.4)
        ax2.set_ylim(0, 1.1)
        ax2.set_title("Hate Speech Class Metrics", fontweight='bold')
        ax2.set_ylabel("Score (0-1)")
        ax2.grid(True, alpha=0.2, axis='y')
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x()+bar.get_width()/2, val+0.02,
                     f'{val:.3f}', ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig2); plt.close()

    st.divider()
    if WORDCLOUD_OK:
        st.markdown("### ☁️ Word Cloud — Most Important Words")
        col_wc1, col_wc2 = st.columns(2)

        for col, label_val, label_name, colormap in [
            (col_wc1, 0, "Not Hate Speech", "Blues"),
            (col_wc2, 1, "Hate Speech",     "Reds"),
        ]:
            with col:
                st.markdown(f"**{label_name}**")
                subset = df[df['label'] == label_val]
                text_combined = ' '.join([' '.join(toks) for toks in subset['no_stop']])
                wc = WordCloud(width=500, height=300, background_color='white',
                               colormap=colormap, max_words=80).generate(text_combined)
                fig_wc, ax_wc = plt.subplots(figsize=(6, 3.5))
                ax_wc.imshow(wc, interpolation='bilinear')
                ax_wc.axis('off')
                ax_wc.set_title(f"Top Words in {label_name}", fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig_wc); plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 8: LIVE PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔮  Live Predictor":
    st.title("🔮 Live Tweet Hate Speech Predictor")
    st.divider()

    st.markdown("""
<div class='concept-box'>
This is the <b>deployment phase</b> of our NLP project.<br>
Enter any tweet and see the model predict whether it contains hate speech,
along with confidence scores and the full preprocessing trace.
</div>
""", unsafe_allow_html=True)

    col_sel, col_info = st.columns([1, 2])
    with col_sel:
        selected_model = st.selectbox("Choose Model + Vectorizer:",
                                       list(model_results.keys()))
    with col_info:
        res_sel = model_results[selected_model]
        st.markdown(f"""
        **Selected Model Stats:**
        - Accuracy: `{res_sel['accuracy']*100:.2f}%`
        - F1-Score: `{res_sel['f1']:.4f}`
        """)

    st.divider()

    example_tweets = [
        "I love today! The weather is amazing and everyone seems happy 😊",
        "These people should be removed from our country #racist",
        "Just had the best coffee ever! Starting the day right ☕",
        "This government is completely useless and corrupt!",
        "Happy birthday to my amazing friend! You are the best! 🎉",
    ]

    tweet_choice = st.selectbox("Or pick an example tweet:", ["Custom input..."] + example_tweets)

    if tweet_choice == "Custom input...":
        user_tweet = st.text_area("Enter your tweet:", height=100,
                                   placeholder="Type any tweet here...")
    else:
        user_tweet = st.text_area("Tweet (edit if you want):", value=tweet_choice, height=100)

    if st.button("🔍 Analyse Tweet", type="primary") and user_tweet.strip():
        with st.spinner("Processing..."):
            cleaned_  = clean_tweet(user_tweet)
            tokens_   = tokenize(cleaned_)
            no_stop_  = remove_stopwords(tokens_)
            stemmed_  = stem_tokens(no_stop_)
            processed_= ' '.join(stemmed_)

            vec = res_sel['vectorizer']
            clf = res_sel['classifier']
            X_new = vec.transform([processed_])
            prediction = clf.predict(X_new)[0]

            if hasattr(clf, 'predict_proba'):
                proba = clf.predict_proba(X_new)[0]
                conf_not_hate  = proba[0] * 100
                conf_hate      = proba[1] * 100
            elif hasattr(clf, 'decision_function'):
                df_score = clf.decision_function(X_new)[0]
                conf_hate     = max(0, min(100, 50 + df_score * 10))
                conf_not_hate = 100 - conf_hate
            else:
                conf_hate     = 80 if prediction == 1 else 20
                conf_not_hate = 100 - conf_hate

        st.divider()
        if prediction == 1:
            st.markdown("""
<div style='background:#fce4ec;border-left:6px solid #e91e63;
padding:1.2rem;border-radius:10px;font-size:1.2rem;'>
⚠️ <b>PREDICTION: HATE SPEECH DETECTED</b><br>
This tweet has been classified as potentially containing hate speech.
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div style='background:#e8f5e9;border-left:6px solid #4caf50;
padding:1.2rem;border-radius:10px;font-size:1.2rem;'>
✅ <b>PREDICTION: NOT HATE SPEECH</b><br>
This tweet does not appear to contain hate speech.
</div>
""", unsafe_allow_html=True)

        st.markdown("### 📊 Confidence Scores")
        col1, col2 = st.columns(2)
        col1.metric("Not Hate Speech", f"{conf_not_hate:.1f}%")
        col2.metric("Hate Speech",     f"{conf_hate:.1f}%")

        fig_conf, ax_conf = plt.subplots(figsize=(8, 2))
        ax_conf.barh(['Hate Speech', 'Not Hate'], [conf_hate, conf_not_hate],
                     color=['#e74c3c', '#27ae60'], edgecolor='black')
        ax_conf.set_xlim(0, 105)
        for i, v in enumerate([conf_hate, conf_not_hate]):
            ax_conf.text(v+0.5, i, f'{v:.1f}%', va='center', fontweight='bold')
        ax_conf.set_title("Model Confidence", fontweight='bold')
        ax_conf.grid(True, alpha=0.2, axis='x')
        plt.tight_layout()
        st.pyplot(fig_conf); plt.close()

        st.markdown("### 🔍 Preprocessing Trace")
        trace_data = {
            'Step': ['1. Original', '2. Cleaned', '3. Tokens',
                     '4. Stop-words Removed', '5. Stemmed', '6. Final Input'],
            'Result': [
                user_tweet[:80] + ('...' if len(user_tweet) > 80 else ''),
                cleaned_[:80],
                str(tokens_[:10]) + ('...' if len(tokens_) > 10 else ''),
                str(no_stop_[:10]) + ('...' if len(no_stop_) > 10 else ''),
                str(stemmed_[:10]) + ('...' if len(stemmed_) > 10 else ''),
                processed_[:80],
            ]
        }
        st.dataframe(pd.DataFrame(trace_data), use_container_width=True, hide_index=True)

        if 'TF-IDF' in selected_model:
            feature_names = vec.get_feature_names_out()
            X_arr = X_new.toarray()[0]
            top_idx = X_arr.argsort()[::-1][:8]
            top_features = [(feature_names[i], X_arr[i])
                            for i in top_idx if X_arr[i] > 0]
            if top_features:
                st.markdown("### 🎯 Most Influential Words (TF-IDF scores)")
                feat_df = pd.DataFrame(top_features, columns=['Word', 'TF-IDF Score'])
                feat_df['TF-IDF Score'] = feat_df['TF-IDF Score'].round(4)
                st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 9: SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📋  Session Summary":
    st.title("📋 FDP Day 3 — Complete Summary")
    st.divider()

    st.markdown("## 🏆 Best Model Performance")
    best_key  = max(model_results, key=lambda k: model_results[k]['f1'])
    best_res  = model_results[best_key]
    col1, col2, col3 = st.columns(3)
    col1.metric("Best Model", best_key.split(' + ')[1])
    col2.metric("Best Accuracy", f"{best_res['accuracy']*100:.2f}%")
    col3.metric("Best F1-Score", f"{best_res['f1']:.4f}")

    st.divider()

    st.markdown("## 📊 All Model Results — Final Comparison")
    rows = []
    for k, r in model_results.items():
        rows.append({'Model': k, 'Accuracy': r['accuracy']*100, 'F1': r['f1']})
    comp_df = pd.DataFrame(rows).sort_values('F1', ascending=False).reset_index(drop=True)
    comp_df['Rank'] = range(1, len(comp_df)+1)
    st.dataframe(comp_df[['Rank','Model','Accuracy','F1']].rename(
        columns={'Accuracy':'Accuracy (%)'}), use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("## 📝 Session Cheat Sheet")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
**📖 SESSION 1 — NLP FUNDAMENTALS**

🔹 **NLP** = Teaching computers to understand human language

🔹 **NLP Pipeline:**
Raw Text → Clean → Tokenize → Remove Stop Words → Stem/Lemmatize → Vectorize → Model

🔹 **Tokenization:** Split text into individual word tokens

🔹 **Stop Words:** Remove common words with no topic information
(the, is, a, and, or...)

🔹 **Stemming:** Cut word suffix → fast, may not be a real word
(studying → studi)

🔹 **Lemmatization:** Find dictionary base form → accurate, always real word
(studying → study, better → good)

🔹 **Stemming vs Lemmatization:**
- Stemming = Scissors (fast, rough)
- Lemmatization = Scalpel (slower, precise)
""")

    with col_b:
        st.markdown("""
**🔤 SESSION 2 — TEXT REPRESENTATION & MODELS**

🔹 **Why numbers?** All ML algorithms need numerical input

🔹 **Corpus** = Full dataset of text documents

🔹 **Vocabulary** = All unique words across corpus

🔹 **Embedding Space** = Geometric space where words are points

🔹 **Bag of Words:** Count word occurrences — simple, ignores order

🔹 **TF-IDF:** Weight words by rarity — more informative than BoW

🔹 **Word Embeddings:** Dense vectors, captures semantic meaning

🔹 **Text Classification:** Assign category to text (Hate/Not-Hate)

🔹 **Sentiment Analysis:** Detect emotion/opinion in text

🔹 **Key metrics:** Accuracy + F1-Score (F1 matters for imbalanced data!)

🔹 **Best model on this dataset:** TF-IDF + Logistic Regression
""")

    st.divider()
    st.success("""
    🎓 **Congratulations!** You have completed a full end-to-end NLP project!
    From raw tweets → preprocessing → vectorization → model training → live prediction → web deployment.

    📅 **Next → Day 4:** Transformer Architecture & Large Language Models (ChatGPT!)
    """)
