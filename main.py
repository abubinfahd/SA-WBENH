"""
=============================================================================
Sentiment Analysis on Bangladeshi English Newspaper Headlines
A Comparative Study of Machine Learning Models
=============================================================================
Submitted to: Multimedia Tools and Applications
Revision addressing: Reviewer #9 and Reviewer #11 major revision comments

Run:
    python sentiment_analysis_pipeline.py

Outputs (all auto-created in ./outputs/):
    logs/run_YYYYMMDD_HHMMSS.txt   — full console log
    csv/                           — all result tables
    images/                        — all figures (PNG, 200 dpi)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 ── Package Installation
# ─────────────────────────────────────────────────────────────────────────────
import subprocess, sys

REQUIRED_PACKAGES = [
    "numpy", "pandas", "matplotlib", "seaborn",
    "scikit-learn", "xgboost", "catboost",
    "imbalanced-learn", "nltk", "wordcloud", "tabulate", "scipy"
]

print("=" * 70)
print("STEP 0: Installing / verifying required packages...")
print("=" * 70)
for pkg in REQUIRED_PACKAGES:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", pkg, "-q"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
print("All packages verified.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 ── Imports & Output Directory Setup
# ─────────────────────────────────────────────────────────────────────────────
import os, warnings, random, logging, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
from tabulate import tabulate
from scipy.stats import randint as sp_randint, uniform

import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud, STOPWORDS

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, label_binarize
from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_val_score, RandomizedSearchCV
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier
)
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    classification_report, cohen_kappa_score,
    roc_curve, auc, precision_recall_curve,
    average_precision_score
)
from imblearn.over_sampling import ADASYN, SMOTE

warnings.filterwarnings("ignore")

# ── Output directories ────────────────────────────────────────────────────────
BASE_OUT  = Path("outputs")
LOG_DIR   = BASE_OUT / "logs"
CSV_DIR   = BASE_OUT / "csv"
IMG_DIR   = BASE_OUT / "images"

for d in [LOG_DIR, CSV_DIR, IMG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Logger: writes to both console and file ───────────────────────────────────
RUN_TS   = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"run_{RUN_TS}.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8")
    ]
)
log = logging.getLogger()

def sep(title=""):
    log.info("=" * 70)
    if title:
        log.info(f"  {title}")
        log.info("=" * 70)

def savefig(name):
    path = IMG_DIR / name
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    log.info(f"  [IMG] Saved → {path}")

def savecsv(df, name):
    path = CSV_DIR / name
    df.to_csv(path, index=False)
    log.info(f"  [CSV] Saved → {path}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 ── Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

sep("STEP 2: Reproducibility & Environment")
log.info("Dataset : Bangladeshi All English Newspapers Daily News Combined Dataset")
log.info("URL     : xyz")
log.info("Seed    : 42 (fixed throughout)")

import sklearn, xgboost, catboost, imblearn
log.info(f"scikit-learn     : {sklearn.__version__}")
log.info(f"xgboost          : {xgboost.__version__}")
log.info(f"catboost         : {catboost.__version__}")
log.info(f"imbalanced-learn : {imblearn.__version__}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 ── NLTK Downloads
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 3: NLTK Downloads")
for resource in ["stopwords", "punkt", "wordnet", "vader_lexicon", "punkt_tab"]:
    nltk.download(resource, quiet=True)
log.info("NLTK resources downloaded.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 ── Load Dataset
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 4: Load Dataset")

# ── Dataset path ──────────────────────────────────────────────────────────────
# Kaggle path (default). Change DATA_PATH if running locally.
KAGGLE_PATH = "xyz"
LOCAL_PATH  = "bangladeshi_all_engish_newspapers_daily_news_combined_dataset.csv"

DATA_PATH = KAGGLE_PATH if os.path.exists(KAGGLE_PATH) else LOCAL_PATH

if not os.path.exists(DATA_PATH):
    log.error(f"Dataset not found at: {DATA_PATH}")
    log.error("Please place the CSV file in the working directory or update DATA_PATH.")
    sys.exit(1)

combine_news = pd.read_csv(DATA_PATH, index_col=0)
log.info(f"Loaded dataset: {combine_news.shape[0]} rows × {combine_news.shape[1]} columns")
log.info(f"Columns: {list(combine_news.columns)}")

df = combine_news[["title"]].copy()
log.info(f"Working with 'title' column — {len(df)} rows initially.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 ── Text Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 5: Text Preprocessing")

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = word_tokenize(text)
    lemmatizer = WordNetLemmatizer()
    lemmatized = [lemmatizer.lemmatize(t) for t in tokens]
    stop_words = set(stopwords.words("english"))
    filtered = [t for t in lemmatized if t not in stop_words]
    return " ".join(filtered)

df["preprocessed_title"] = df["title"].apply(preprocess_text)

blank_idx = df[df["preprocessed_title"].apply(lambda x: x.strip() == "")].index
log.info(f"Dropped {len(blank_idx)} blank / Bangla-only rows.")
df = df.drop(blank_idx).reset_index(drop=True)
log.info(f"Rows after cleaning: {len(df)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 ── VADER Sentiment Labelling & Label Quality Assessment
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 6: VADER Sentiment Labelling & Label Quality Assessment")

sia = SentimentIntensityAnalyzer()

def get_sentiment_label(compound_score):
    if compound_score >= 0.5:
        return "positive"
    elif compound_score <= -0.5:
        return "negative"
    else:
        return "neutral"

df["Sentiment Scores"] = df["preprocessed_title"].apply(lambda x: sia.polarity_scores(x))
df["Compound Score"]   = df["Sentiment Scores"].apply(lambda x: x["compound"])
df["Sentiment"]        = df["Compound Score"].apply(get_sentiment_label)

borderline_pct = len(df[(df["Compound Score"] > -0.5) & (df["Compound Score"] < 0.5)]) / len(df) * 100
log.info(f"Sentiment label counts: {dict(df['Sentiment'].value_counts())}")
log.info(f"Borderline neutral zone (|compound| < 0.5): {borderline_pct:.1f}% of data")
log.info("NOTE: VADER is a weak labelling heuristic — compound score distribution "
         "reflects potential label noise in politically constrained media.")

# ── Figure 1: VADER Label Quality ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df["Compound Score"], bins=40, color="steelblue", edgecolor="white", alpha=0.85)
axes[0].axvline(0.5,  color="green", linestyle="--", lw=1.5, label="Positive threshold (0.5)")
axes[0].axvline(-0.5, color="red",   linestyle="--", lw=1.5, label="Negative threshold (−0.5)")
axes[0].set_xlabel("VADER Compound Score", fontsize=12)
axes[0].set_ylabel("Frequency", fontsize=12)
axes[0].set_title("Distribution of VADER Compound Scores", fontsize=13, fontweight="bold")
axes[0].legend(fontsize=10)
axes[0].text(0.05, 0.95, f"Neutral zone ({borderline_pct:.1f}%)\n(|compound| < 0.5)",
             transform=axes[0].transAxes, fontsize=9, va="top", color="gray")
axes[0].spines[["top","right"]].set_visible(False)

label_counts = df["Sentiment"].value_counts()
colors_pie = {"neutral": "#2ecc71", "negative": "#3498db", "positive": "#e74c3c"}
pie_colors = [colors_pie[l] for l in label_counts.index]
axes[1].pie(label_counts.values, labels=label_counts.index, autopct="%1.1f%%",
            colors=pie_colors, startangle=90, textprops={"fontsize": 11})
axes[1].set_title("Class Distribution (VADER Labels)", fontsize=13, fontweight="bold")

plt.tight_layout()
savefig("fig01_vader_label_quality.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 ── Label Encoding & Class Distribution Table
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 7: Label Encoding & Class Distribution")

label_encoder = LabelEncoder()
label_encoder.fit(df["Sentiment"])
df["target"] = label_encoder.transform(df["Sentiment"])
log.info(f"Encoding map: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

frequency_dict = dict(Counter(df["target"]))
total_sum = sum(frequency_dict.values())

dist_table = pd.DataFrame({
    "Class": ["Negative (0)", "Neutral (1)", "Positive (2)"],
    "Frequency (N)": [frequency_dict.get(0,0), frequency_dict.get(1,0), frequency_dict.get(2,0)],
    "Percentage (%)": [
        round(frequency_dict.get(0,0)/total_sum*100, 2),
        round(frequency_dict.get(1,0)/total_sum*100, 2),
        round(frequency_dict.get(2,0)/total_sum*100, 2)
    ]
})
dist_table.loc[len(dist_table)] = ["Total", total_sum, 100.00]
log.info("\nTable 1 — Original class distribution (before ADASYN):\n" +
         dist_table.to_string(index=False))
savecsv(dist_table, "table1_original_class_distribution.csv")

# ── Figure 2: Score distribution per class ───────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
palette = {"negative": "#3498db", "neutral": "#2ecc71", "positive": "#e74c3c"}
for sentiment, color in palette.items():
    subset = df[df["Sentiment"] == sentiment]["Compound Score"]
    ax.hist(subset, bins=20, alpha=0.65, color=color, edgecolor="white",
            label=sentiment.capitalize())
ax.set_xlabel("Compound Score", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("VADER Compound Score Distribution per Sentiment Class", fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
savefig("fig02_score_distribution_per_class.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 ── Exploratory Data Analysis (Word Clouds + Frequency)
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 8: Exploratory Data Analysis")

positive_text = " ".join(df[df["Sentiment"]=="positive"]["preprocessed_title"])
negative_text = " ".join(df[df["Sentiment"]=="negative"]["preprocessed_title"])
neutral_text  = " ".join(df[df["Sentiment"]=="neutral"] ["preprocessed_title"])

# ── Figure 3: Word Clouds ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
wc_config = dict(width=600, height=400, background_color="white", max_words=80, colormap="RdYlGn")
for ax, text, title in zip(axes,
    [positive_text, negative_text, neutral_text],
    ["Positive Headlines", "Negative Headlines", "Neutral Headlines"]):
    wc = WordCloud(**wc_config).generate(text if text.strip() else "no data")
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axis("off")
plt.suptitle("Word Clouds by Sentiment Class", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
savefig("fig03_wordclouds.png")

# ── Figure 4: Top-20 word frequency ──────────────────────────────────────────
def plot_word_frequency(text, title, ax, color):
    tokens = word_tokenize(text)
    filtered = [w.lower() for w in tokens
                if w.isalpha()
                and w.lower() not in stopwords.words("english")
                and w.lower() not in STOPWORDS]
    word_counts = Counter(filtered)
    if not word_counts:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title(title); return
    words, freqs = zip(*word_counts.most_common(20))
    ax.barh(words[::-1], freqs[::-1], color=color, edgecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Frequency")
    ax.spines[["top","right"]].set_visible(False)

fig, axes = plt.subplots(1, 3, figsize=(18, 7))
plot_word_frequency(positive_text, "Top 20 Words — Positive", axes[0], "#e74c3c")
plot_word_frequency(negative_text, "Top 20 Words — Negative", axes[1], "#3498db")
plot_word_frequency(neutral_text,  "Top 20 Words — Neutral",  axes[2], "#2ecc71")
plt.suptitle("Top 20 Most Frequent Words by Sentiment Class", fontsize=14, fontweight="bold")
plt.tight_layout()
savefig("fig04_word_frequency.png")

log.info("EDA figures saved.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 ── Feature Engineering: TF-IDF + PCA
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 9: Feature Engineering — TF-IDF + PCA")

X = df["preprocessed_title"]
y = df["target"].values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
log.info(f"Train: {X_train_raw.shape[0]} samples | Test: {X_test_raw.shape[0]} samples")
log.info(f"Train class dist : {dict(Counter(y_train))}")
log.info(f"Test  class dist : {dict(Counter(y_test))}")

# TF-IDF
tfidf = TfidfVectorizer(max_features=2000)
X_train_tfidf = tfidf.fit_transform(X_train_raw).toarray()
X_test_tfidf  = tfidf.transform(X_test_raw).toarray()
log.info(f"TF-IDF shape — Train: {X_train_tfidf.shape}, Test: {X_test_tfidf.shape}")

# PCA analysis
pca_full = PCA(random_state=RANDOM_STATE)
pca_full.fit(X_train_tfidf)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
n_components_95 = int(np.argmax(cumulative_variance >= 0.95) + 1)
n_components_99 = int(np.argmax(cumulative_variance >= 0.99) + 1)
log.info(f"PCA components for 95% variance: {n_components_95}")
log.info(f"PCA components for 99% variance: {n_components_99}")

# ── Figure 5: PCA Explained Variance ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(range(1, len(pca_full.explained_variance_ratio_)+1),
             pca_full.explained_variance_ratio_, color="steelblue", lw=1.5)
axes[0].set_xlabel("Number of Components"); axes[0].set_ylabel("Explained Variance Ratio")
axes[0].set_title("Per-Component Explained Variance", fontweight="bold")
axes[0].spines[["top","right"]].set_visible(False)

axes[1].plot(range(1, len(cumulative_variance)+1), cumulative_variance, color="darkorange", lw=2)
axes[1].axhline(0.95, color="red",   linestyle="--", lw=1.2, label=f"95% ({n_components_95} components)")
axes[1].axhline(0.99, color="green", linestyle="--", lw=1.2, label=f"99% ({n_components_99} components)")
axes[1].set_xlabel("Number of Components"); axes[1].set_ylabel("Cumulative Explained Variance")
axes[1].set_title("Cumulative Explained Variance (PCA)", fontweight="bold")
axes[1].legend(fontsize=10)
axes[1].spines[["top","right"]].set_visible(False)
plt.tight_layout()
savefig("fig05_pca_variance.png")

# Apply PCA (95% threshold)
pca = PCA(n_components=n_components_95, random_state=RANDOM_STATE)
X_train_pca = pca.fit_transform(X_train_tfidf)
X_test_pca  = pca.transform(X_test_tfidf)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_pca)
X_test_scaled  = scaler.transform(X_test_pca)

# Non-PCA version (for ablation)
scaler_nopca = MinMaxScaler()
X_train_nopca = scaler_nopca.fit_transform(X_train_tfidf)
X_test_nopca  = scaler_nopca.transform(X_test_tfidf)

log.info(f"After PCA+Scaling — Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
log.info(f"Dimensionality: 2000 → {n_components_95} ({n_components_95/2000*100:.1f}% of original)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 ── Class Balancing: ADASYN + SMOTE Comparison
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 10: Class Balancing — ADASYN (+ SMOTE Comparison)")

adasyn = ADASYN(random_state=RANDOM_STATE)
X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train_scaled, y_train)

smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

before       = Counter(y_train)
after_adasyn = Counter(y_train_adasyn)
after_smote  = Counter(y_train_smote)

log.info(f"Before oversampling : {dict(before)}")
log.info(f"After ADASYN        : {dict(after_adasyn)}")
log.info(f"After SMOTE         : {dict(after_smote)}")

# Table 2: Post-ADASYN distribution
total_adasyn = sum(after_adasyn.values())
adasyn_table = pd.DataFrame({
    "Sentiment":      ["Positive", "Neutral", "Negative"],
    "Frequency (N)":  [after_adasyn.get(2,0), after_adasyn.get(1,0), after_adasyn.get(0,0)],
    "Percentage (%)": [
        round(after_adasyn.get(2,0)/total_adasyn*100, 2),
        round(after_adasyn.get(1,0)/total_adasyn*100, 2),
        round(after_adasyn.get(0,0)/total_adasyn*100, 2)
    ]
})
adasyn_table.loc[len(adasyn_table)] = ["Total", total_adasyn, 100.00]
log.info("\nTable 2 — Class distribution AFTER ADASYN:\n" + adasyn_table.to_string(index=False))
savecsv(adasyn_table, "table2_adasyn_class_distribution.csv")

# ── Figure 6: Before / ADASYN / SMOTE bar comparison ─────────────────────────
CLASS_NAMES = ["Negative", "Neutral", "Positive"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
titles = ["Before Oversampling", "After ADASYN", "After SMOTE"]
distributions = [before, after_adasyn, after_smote]
bar_colors = ["#3498db", "#2ecc71", "#e74c3c"]
class_label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

for ax, dist, title in zip(axes, distributions, titles):
    classes = [class_label_map[k] for k in sorted(dist.keys())]
    counts  = [dist[k] for k in sorted(dist.keys())]
    bars = ax.bar(classes, counts, color=bar_colors, edgecolor="white", alpha=0.85)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(count), ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_ylabel("Sample Count")
    ax.spines[["top","right"]].set_visible(False)

plt.suptitle("Class Distributions Before and After Oversampling (Training Set)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("fig06_class_distribution_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 11 ── Baseline Model Comparison
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 11: Baseline Model Comparison (Default Hyperparameters)")

baseline_classifiers = [
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    RandomForestClassifier(random_state=RANDOM_STATE),
    AdaBoostClassifier(random_state=RANDOM_STATE),
    GradientBoostingClassifier(random_state=RANDOM_STATE),
    CatBoostClassifier(logging_level="Silent", random_state=RANDOM_STATE),
    XGBClassifier(random_state=RANDOM_STATE, verbosity=0)
]

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
baseline_rows = []

for clf in baseline_classifiers:
    cv_scores = cross_val_score(clf, X_train_adasyn, y_train_adasyn, cv=cv, scoring="accuracy")
    clf.fit(X_train_adasyn, y_train_adasyn)
    y_pred   = clf.predict(X_test_scaled)
    acc_test = accuracy_score(y_test, y_pred)
    kappa    = cohen_kappa_score(y_test, y_pred)
    baseline_rows.append({
        "Classifier":           type(clf).__name__,
        "CV Accuracy (mean)":   round(cv_scores.mean(), 4),
        "CV Accuracy (std)":    round(cv_scores.std(), 4),
        "Test Accuracy":        round(acc_test, 4),
        "Cohen's κ":            round(kappa, 4)
    })
    log.info(f"  {type(clf).__name__:<30} CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}  "
             f"Test={acc_test:.4f}  κ={kappa:.4f}")

baseline_df = pd.DataFrame(baseline_rows).sort_values("Test Accuracy", ascending=False)
log.info("\nBaseline Results:\n" + baseline_df.to_string(index=False))
savecsv(baseline_df, "table_baseline_comparison.csv")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 12 ── Ablation Study
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 12: Ablation Study — Pipeline Variants (XGBoost)")

_adasyn_nopca = ADASYN(random_state=RANDOM_STATE)
_X_nopca_adasyn, _y_nopca_adasyn = _adasyn_nopca.fit_resample(X_train_nopca, y_train)

ablation_configs = {
    "TF-IDF only (no PCA, no ADASYN)":       (X_train_nopca,    y_train,          X_test_nopca),
    "TF-IDF + PCA (no ADASYN)":               (X_train_scaled,   y_train,          X_test_scaled),
    "TF-IDF + ADASYN (no PCA)":               (_X_nopca_adasyn,  _y_nopca_adasyn,  X_test_nopca),
    "TF-IDF + PCA + ADASYN (Full pipeline)":  (X_train_adasyn,   y_train_adasyn,   X_test_scaled),
}

ablation_rows = []
for config_name, (X_tr, y_tr, X_te) in ablation_configs.items():
    clf = XGBClassifier(random_state=RANDOM_STATE, verbosity=0)
    cv_abl = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(clf, X_tr, y_tr, cv=cv_abl, scoring="accuracy")
    clf.fit(X_tr, y_tr)
    y_pred   = clf.predict(X_te)
    acc_test = accuracy_score(y_test, y_pred)
    kappa    = cohen_kappa_score(y_test, y_pred)
    ablation_rows.append({
        "Pipeline Configuration": config_name,
        "CV Accuracy (mean)":     round(cv_scores.mean(), 4),
        "CV Accuracy (std)":      round(cv_scores.std(), 4),
        "Test Accuracy":          round(acc_test, 4),
        "Cohen's κ":              round(kappa, 4)
    })
    log.info(f"  {config_name}")
    log.info(f"    CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}  Test={acc_test:.4f}  κ={kappa:.4f}")

ablation_df = pd.DataFrame(ablation_rows)
log.info("\nTable 3 — Ablation Study:\n" + ablation_df.to_string(index=False))
savecsv(ablation_df, "table3_ablation_study.csv")

# ── Figure 7: Ablation bar chart ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
short_names = [r.replace(" (", "\n(") for r in ablation_df["Pipeline Configuration"]]
accs = ablation_df["Test Accuracy"].tolist()
colors_abl = ["#95a5a6", "#3498db", "#e67e22", "#e74c3c"]
bars = ax.bar(short_names, accs, color=colors_abl, edgecolor="white", width=0.55)
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{acc:.3f}", ha="center", fontsize=10, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Test Accuracy", fontsize=12)
ax.set_title("Ablation Study: XGBoost Test Accuracy across Pipeline Variants",
             fontsize=13, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
savefig("fig07_ablation_study.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 13 ── Hyperparameter Tuning
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 13: Hyperparameter Tuning (RandomizedSearchCV, 10-fold Stratified CV)")

stratified_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
N_ITER = 20   # increase for more thorough search

xgb_param_grid = {
    "n_estimators":     sp_randint(50, 300),
    "learning_rate":    uniform(0.01, 0.3),
    "max_depth":        sp_randint(3, 10),
    "subsample":        uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.5, 0.5),
    "reg_alpha":        uniform(0.0, 0.5),
    "reg_lambda":       uniform(0.5, 1.5)
}
cat_param_grid = {
    "iterations":     sp_randint(100, 500),
    "learning_rate":  uniform(0.01, 0.3),
    "max_depth":      sp_randint(3, 10),
    "l2_leaf_reg":    sp_randint(1, 10),
    "subsample":      uniform(0.5, 0.5),
    "bootstrap_type": ["Bernoulli"]
}
dt_param_grid = {
    "max_depth":         sp_randint(3, 20),
    "min_samples_split": sp_randint(2, 11),
    "min_samples_leaf":  sp_randint(1, 10),
    "ccp_alpha":         uniform(0.0, 0.1)
}
rf_param_grid = {
    "n_estimators":      sp_randint(50, 300),
    "max_depth":         sp_randint(3, 20),
    "min_samples_split": sp_randint(2, 20),
    "min_samples_leaf":  sp_randint(1, 10),
    "bootstrap":         [True, False]
}
gb_param_grid = {
    "n_estimators":      sp_randint(50, 300),
    "learning_rate":     uniform(0.01, 0.3),
    "max_depth":         sp_randint(3, 10),
    "subsample":         uniform(0.5, 0.5),
    "min_samples_split": sp_randint(2, 20),
    "min_samples_leaf":  sp_randint(1, 10)
}

searches = {
    "XGBoost":          (XGBClassifier(random_state=RANDOM_STATE, verbosity=0), xgb_param_grid),
    "CatBoost":         (CatBoostClassifier(logging_level="Silent", random_state=RANDOM_STATE), cat_param_grid),
    "DecisionTree":     (DecisionTreeClassifier(random_state=RANDOM_STATE), dt_param_grid),
    "RandomForest":     (RandomForestClassifier(random_state=RANDOM_STATE), rf_param_grid),
    "GradientBoosting": (GradientBoostingClassifier(random_state=RANDOM_STATE), gb_param_grid),
}

best_models      = {}
best_params_dict = {}

for name, (estimator, param_grid) in searches.items():
    log.info(f"  Tuning {name} (n_iter={N_ITER})...")
    rs = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        n_iter=N_ITER,
        scoring="accuracy",
        cv=stratified_kfold,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rs.fit(X_train_adasyn, y_train_adasyn)
    best_models[name]      = rs.best_estimator_
    best_params_dict[name] = rs.best_params_
    log.info(f"    Best CV accuracy: {rs.best_score_:.4f}")
    log.info(f"    Best params: {rs.best_params_}")

# Table 4: Hyperparameter summary
param_rows = []
for model_name, params in best_params_dict.items():
    for param_name, value in sorted(params.items()):
        param_rows.append({"Model": model_name, "Parameter": param_name, "Best Value": str(value)})
hyperparams_df = pd.DataFrame(param_rows)
log.info("\nTable 4 — Hyperparameter Summary:\n" + hyperparams_df.to_string(index=False))
savecsv(hyperparams_df, "table4_hyperparameter_summary.csv")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 14 ── Model Evaluation: Accuracy, Kappa, Per-class Metrics
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 14: Model Evaluation — All Metrics")

evaluation_rows = []
predictions = {}

for clf_name, model in best_models.items():
    y_pred = model.predict(X_test_scaled)
    predictions[clf_name] = y_pred

    acc    = accuracy_score(y_test, y_pred)
    kappa  = cohen_kappa_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=CLASS_NAMES, output_dict=True)

    row = {"Model": clf_name, "Accuracy": round(acc, 4), "Cohen's κ": round(kappa, 4)}
    for cls in CLASS_NAMES:
        row[f"Precision-{cls}"] = round(report[cls]["precision"], 4)
        row[f"Recall-{cls}"]    = round(report[cls]["recall"],    4)
        row[f"F1-{cls}"]        = round(report[cls]["f1-score"],  4)
    row["Macro F1"]    = round(report["macro avg"]["f1-score"],    4)
    row["Weighted F1"] = round(report["weighted avg"]["f1-score"], 4)
    evaluation_rows.append(row)
    log.info(f"  {clf_name:<20} Acc={acc:.4f}  κ={kappa:.4f}  MacroF1={row['Macro F1']:.4f}")

eval_df = pd.DataFrame(evaluation_rows).sort_values("Accuracy", ascending=False)
log.info("\nTable 5 — Comprehensive Evaluation Metrics:\n" + eval_df.to_string(index=False))
savecsv(eval_df, "table5_comprehensive_metrics.csv")

# ── Figure 8: Accuracy comparison bar chart ───────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
sorted_df = eval_df.sort_values("Accuracy")
colors_bar = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_df)))
bars = ax.barh(sorted_df["Model"], sorted_df["Accuracy"], color=colors_bar, edgecolor="white")
for bar, acc in zip(bars, sorted_df["Accuracy"]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f"{acc:.4f}", va="center", fontsize=10, fontweight="bold")
ax.set_xlim(0, 1.08)
ax.set_xlabel("Test Accuracy", fontsize=12)
ax.set_title("Model Comparison — Test Accuracy (Tuned Models)", fontsize=13, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
savefig("fig08_model_accuracy_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 15 ── Confusion Matrices (All Models)
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 15: Confusion Matrices — All Models")

n_models = len(predictions)
ncols    = 3
nrows    = (n_models + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(18, 6 * nrows))
axes = axes.flatten()

for idx, (clf_name, y_pred) in enumerate(predictions.items()):
    cm      = confusion_matrix(y_test, y_pred)
    acc     = accuracy_score(y_test, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    sns.heatmap(cm_norm, annot=False, cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=axes[idx], linewidths=0.5, linecolor="white", cbar=True)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[idx].text(j+0.5, i+0.5,
                           f"{cm[i,j]}\n({cm_norm[i,j]:.2f})",
                           ha="center", va="center", fontsize=9,
                           color="white" if cm_norm[i,j] > 0.6 else "black")

    axes[idx].set_title(f"{clf_name}\nAccuracy: {acc:.4f}", fontsize=11, fontweight="bold")
    axes[idx].set_xlabel("Predicted Label", fontsize=10)
    axes[idx].set_ylabel("True Label", fontsize=10)

for extra in range(n_models, len(axes)):
    axes[extra].set_visible(False)

plt.suptitle("Confusion Matrices — All Tuned Models (Normalised + Raw Counts)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
savefig("fig09_confusion_matrices_all.png")

# Standalone XGBoost confusion matrix
y_pred_xgb = predictions["XGBoost"]
cm_xgb     = confusion_matrix(y_test, y_pred_xgb)
cm_norm_xgb = cm_xgb.astype("float") / cm_xgb.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm_norm_xgb, annot=False, cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            ax=ax, linewidths=0.8, linecolor="white", cbar=True)
for i in range(3):
    for j in range(3):
        ax.text(j+0.5, i+0.5,
                f"{cm_xgb[i,j]}\n({cm_norm_xgb[i,j]:.2f})",
                ha="center", va="center", fontsize=11,
                color="white" if cm_norm_xgb[i,j] > 0.6 else "black")
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title("XGBoost — Confusion Matrix (Normalised + Raw Counts)", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("fig10_xgb_confusion_matrix.png")

log.info("Confusion matrices saved.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 16 ── ROC Curves (One-vs-Rest, All Models)
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 16: ROC Curves — One-vs-Rest, All Models")

y_test_bin   = label_binarize(y_test, classes=[0, 1, 2])
line_styles  = ["-", "--", "-."]
class_colors = ["#e74c3c", "#2ecc71", "#3498db"]

fig, axes = plt.subplots(nrows, ncols, figsize=(18, 6 * nrows))
axes = axes.flatten()

for idx, (clf_name, model) in enumerate(best_models.items()):
    y_score = model.predict_proba(X_test_scaled)
    for i, (cls_name, color, ls) in enumerate(zip(CLASS_NAMES, class_colors, line_styles)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        axes[idx].plot(fpr, tpr, lw=2, color=color, linestyle=ls,
                       label=f"{cls_name} (AUC={roc_auc:.3f})")
    axes[idx].plot([0,1],[0,1], "k--", lw=1, alpha=0.5)
    axes[idx].set_xlim([0,1]); axes[idx].set_ylim([0,1.05])
    axes[idx].set_xlabel("False Positive Rate", fontsize=9)
    axes[idx].set_ylabel("True Positive Rate", fontsize=9)
    axes[idx].set_title(f"ROC — {clf_name}", fontsize=11, fontweight="bold")
    axes[idx].legend(fontsize=8, loc="lower right")
    axes[idx].spines[["top","right"]].set_visible(False)

for extra in range(n_models, len(axes)):
    axes[extra].set_visible(False)

plt.suptitle("ROC Curves — All Tuned Models (One-vs-Rest)", fontsize=14, fontweight="bold")
plt.tight_layout()
savefig("fig11_roc_curves_all.png")
log.info("ROC curves saved.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 17 ── Precision-Recall Curves (All Models)
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 17: Precision-Recall Curves — All Models")

fig, axes = plt.subplots(nrows, ncols, figsize=(18, 6 * nrows))
axes = axes.flatten()

for idx, (clf_name, model) in enumerate(best_models.items()):
    y_score = model.predict_proba(X_test_scaled)
    for i, (cls_name, color, ls) in enumerate(zip(CLASS_NAMES, class_colors, line_styles)):
        precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
        ap = average_precision_score(y_test_bin[:, i], y_score[:, i])
        axes[idx].plot(recall, precision, lw=2, color=color, linestyle=ls,
                       label=f"{cls_name} (AP={ap:.3f})")
    axes[idx].set_xlim([0,1]); axes[idx].set_ylim([0,1.05])
    axes[idx].set_xlabel("Recall", fontsize=9)
    axes[idx].set_ylabel("Precision", fontsize=9)
    axes[idx].set_title(f"PR Curve — {clf_name}", fontsize=11, fontweight="bold")
    axes[idx].legend(fontsize=8, loc="upper right")
    axes[idx].spines[["top","right"]].set_visible(False)

for extra in range(n_models, len(axes)):
    axes[extra].set_visible(False)

plt.suptitle("Precision-Recall Curves — All Tuned Models", fontsize=14, fontweight="bold")
plt.tight_layout()
savefig("fig12_pr_curves_all.png")
log.info("Precision-Recall curves saved.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 18 ── XGBoost Feature Importance
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 18: XGBoost Feature Importance")

xgb_best      = best_models["XGBoost"]
importances   = xgb_best.feature_importances_
top_n         = 30
top_indices   = np.argsort(importances)[-top_n:][::-1]
top_importances = importances[top_indices]
top_labels    = [f"PC{i+1}" for i in top_indices]

fig, ax = plt.subplots(figsize=(11, 7))
colors_imp = plt.cm.viridis(np.linspace(0.2, 0.9, top_n))
ax.barh(top_labels[::-1], top_importances[::-1], color=colors_imp, edgecolor="white")
ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
ax.set_title(f"XGBoost: Top {top_n} PCA Component Importances", fontsize=13, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
savefig("fig13_xgb_feature_importance_pca.png")

# Map PCA components → top TF-IDF words
vocab     = tfidf.get_feature_names_out()
n_show    = 5
n_comps_show = min(15, pca.n_components_)
word_map_rows = []
log.info(f"\nTop {n_show} TF-IDF words per most important PCA component:")
for rank in range(n_comps_show):
    comp_idx = top_indices[rank]
    if comp_idx >= pca.components_.shape[0]:
        continue
    component      = pca.components_[comp_idx]
    top_word_idx   = np.argsort(np.abs(component))[-n_show:][::-1]
    top_words      = [vocab[i] for i in top_word_idx]
    word_map_rows.append({"Component": f"PC{comp_idx+1}", "Top Words": ", ".join(top_words),
                          "Importance": round(importances[comp_idx], 6)})
    log.info(f"  PC{comp_idx+1:<5}  {', '.join(top_words)}")

word_map_df = pd.DataFrame(word_map_rows)
savecsv(word_map_df, "table_xgb_pca_word_mapping.csv")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 19 ── Sensitivity, Specificity, PPV, NPV — Per-class
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 19: Per-class Sensitivity, Specificity, PPV, NPV")

def compute_per_class_metrics(y_true, y_pred, class_names):
    cm   = confusion_matrix(y_true, y_pred)
    rows = []
    for i, cls in enumerate(class_names):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = cm.sum() - TP - FP - FN
        sensitivity  = TP / (TP + FN) if (TP + FN) > 0 else 0
        specificity  = TN / (TN + FP) if (TN + FP) > 0 else 0
        ppv          = TP / (TP + FP) if (TP + FP) > 0 else 0
        npv          = TN / (TN + FN) if (TN + FN) > 0 else 0
        rows.append({"Class": cls, "TP": TP, "FP": FP, "FN": FN, "TN": TN,
                     "Sensitivity (Recall)": round(sensitivity, 4),
                     "Specificity":          round(specificity, 4),
                     "PPV (Precision)":      round(ppv, 4),
                     "NPV":                  round(npv, 4)})
    return pd.DataFrame(rows)

all_per_class = []
for clf_name, y_pred in predictions.items():
    metrics_df = compute_per_class_metrics(y_test, y_pred, CLASS_NAMES)
    metrics_df.insert(0, "Model", clf_name)
    all_per_class.append(metrics_df)

full_eval_df = pd.concat(all_per_class, ignore_index=True)
log.info("\nTable 6 — Per-class Metrics:\n" + full_eval_df.to_string(index=False))
savecsv(full_eval_df, "table6_per_class_sp_sn_ppv_npv.csv")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 20 ── Final Summary Table
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 20: Final Summary Table")

summary_rows = []
for clf_name, y_pred in predictions.items():
    acc   = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    rep   = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
    summary_rows.append({
        "Model":             clf_name,
        "Accuracy":          round(acc, 4),
        "Cohen's κ":         round(kappa, 4),
        "Macro Precision":   round(rep["macro avg"]["precision"], 4),
        "Macro Recall":      round(rep["macro avg"]["recall"], 4),
        "Macro F1":          round(rep["macro avg"]["f1-score"], 4),
        "Weighted F1":       round(rep["weighted avg"]["f1-score"], 4),
    })

summary_df = pd.DataFrame(summary_rows).sort_values("Accuracy", ascending=False)
log.info("\nTable 7 — Final Model Summary:\n" + summary_df.to_string(index=False))
savecsv(summary_df, "table7_final_summary.csv")

# Best model report
best_model_name = summary_df.iloc[0]["Model"]
best_y_pred     = predictions[best_model_name]
log.info(f"\n{'='*70}")
_best_acc   = summary_df.iloc[0]["Accuracy"]
_best_kappa = summary_df.iloc[0]["Cohen's κ"]
log.info(f"BEST MODEL: {best_model_name}  (Accuracy={_best_acc}  κ={_best_kappa})")
log.info(f"{'='*70}")
log.info("\nClassification Report:\n" +
         classification_report(y_test, best_y_pred, target_names=CLASS_NAMES))
log.info(f"\nBest Hyperparameters ({best_model_name}):")
for k, v in sorted(best_params_dict[best_model_name].items()):
    log.info(f"  {k}: {v}")

# ── Figure 14: XGBoost classification report heatmap ─────────────────────────
xgb_report = classification_report(
    y_test, predictions["XGBoost"],
    target_names=CLASS_NAMES, output_dict=True
)
report_df = pd.DataFrame(xgb_report).transpose().iloc[:3][["precision","recall","f1-score","support"]]
report_df["support"] = report_df["support"].astype(int)

fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(report_df[["precision","recall","f1-score"]].astype(float),
            annot=True, fmt=".4f", cmap="YlOrRd", ax=ax,
            linewidths=0.5, linecolor="white",
            xticklabels=["Precision","Recall","F1-Score"],
            yticklabels=CLASS_NAMES)
ax.set_title("XGBoost — Classification Report Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("fig14_xgb_classification_report_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 21 ── Final Output Summary
# ─────────────────────────────────────────────────────────────────────────────
sep("STEP 21: Output Summary")

log.info(f"\nAll outputs saved under: {BASE_OUT.resolve()}\n")

log.info("── CSV Tables ──────────────────────────────────────────────────")
for f in sorted(CSV_DIR.glob("*.csv")):
    log.info(f"  {f}")

log.info("\n── PNG Figures ─────────────────────────────────────────────────")
for f in sorted(IMG_DIR.glob("*.png")):
    log.info(f"  {f}")

log.info("\n── Log File ────────────────────────────────────────────────────")
log.info(f"  {LOG_FILE.resolve()}")

log.info(f"\nPipeline completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log.info("=" * 70)