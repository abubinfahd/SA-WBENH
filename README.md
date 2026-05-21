# Sentiment Analysis on Bangladeshi English Newspaper Headlines
## A Comparative Study of Machine Learning Models

This repository contains a comprehensive, end-to-end machine learning pipeline for performing sentiment analysis on headlines from Bangladeshi English newspapers. It compares several state-of-the-art classifier models, performs hyperparameter optimization, and runs detailed ablation studies to validate each step of the pipeline.

---

## 📌 Project Overview
Newspaper headlines in politically and socially constrained environments like Bangladesh often display distinct sentiment characteristics. This project implements a robust machine learning pipeline to:
1. **Preprocess and clean** noisy, domain-specific text.
2. **Label headlines** programmatically using VADER (Valence Aware Dictionary and sEntiment Reasoner).
3. **Handle class imbalance** using advanced oversampling techniques (ADASYN vs. SMOTE).
4. **Reduce dimensionality** while retaining critical information (TF-IDF + PCA).
5. **Compare baseline and hyperparameter-tuned** classifiers (Decision Tree, Random Forest, AdaBoost, Gradient Boosting, CatBoost, and XGBoost).
6. **Evaluate model performance** comprehensively via Accuracy, Cohen's Kappa, Sensitivity, Specificity, PPV, NPV, ROC, and Precision-Recall curves.

---

## 📊 Dataset Details
* **Name**: Bangladeshi All English Newspapers Daily News Combined Dataset
* **Source**: [Kaggle Dataset Link](https://www.kaggle.com/datasets/shakirulhabib/bangladeshi-all-english-newspapers-daily-news)
* **Target Column**: `title` (Newspaper Headline)
* **Format**: CSV file containing daily news articles and headlines.

---

## ⚙️ Pipeline Steps & Methodology

The entire process is automated in [main.py](file:///c:/Users/FAHD/OneDrive/Desktop/Sentiment_code/main.py) and is executed through 21 sequential steps:

```mermaid
graph TD
    A[Load Dataset] --> B[Text Preprocessing]
    B --> C[VADER Weak Labeling]
    C --> D[Feature Engineering: TF-IDF]
    D --> E[Dimensionality Reduction: PCA]
    E --> F[Class Balancing: ADASYN / SMOTE]
    F --> G[Baseline Classifier Comparison]
    G --> H[Pipeline Ablation Study]
    H --> I[Hyperparameter Tuning: RandomizedSearchCV]
    I --> J[Comprehensive Evaluation & Plotting]
```

### Detailed Execution Steps:
* **Step 0 & 1: Environment & Setup** — Verifies and installs all required packages; sets up output directories and dual-channel logging (console + file).
* **Step 2: Reproducibility** — Secures a fixed seed (`42`) across all random generators (numpy, random, scikit-learn, etc.).
* **Step 3: Natural Language Toolkit (NLTK) Setup** — Automatically fetches required linguistic resources (`stopwords`, `punkt`, `wordnet`, `vader_lexicon`).
* **Step 4: Load Dataset** — Reads the headline dataset, falling back to local paths if not run on Kaggle.
* **Step 5: Text Preprocessing** — Includes case folding, punctuation removal, word tokenization, lemmatization using WordNet, and stopword exclusion.
* **Step 6 & 7: VADER Labelling & Encoding** — Determines polarity. Compound scores $\ge 0.5$ are mapped to **Positive (2)**, $\le -0.5$ to **Negative (0)**, and the remainder to **Neutral (1)**.
* **Step 8: Exploratory Data Analysis (EDA)** — Generates word clouds and calculates word frequency statistics for each sentiment class.
* **Step 9: Feature Engineering** — Extracts TF-IDF features (max 2,000 features) and applies Principal Component Analysis (PCA) to retain 95% of explained variance, followed by Min-Max Scaling.
* **Step 10: Oversampling / Class Balancing** — Addresses minority class representation by applying ADASYN (Adaptive Synthetic) and compares it with standard SMOTE.
* **Step 11: Baseline Model Comparison** — Trains default versions of 6 classifiers using 10-fold Stratified Cross-Validation.
* **Step 12: Ablation Study** — Evaluates performance drops when excluding PCA and/or ADASYN from the pipeline.
* **Step 13: Hyperparameter Tuning** — Employs `RandomizedSearchCV` to optimize estimators (XGBoost, CatBoost, Decision Tree, Random Forest, and Gradient Boosting).
* **Step 14 to 17: Performance Visualization** — Automatically outputs confusion matrices, One-vs-Rest ROC curves, and Precision-Recall curves.
* **Step 18: Feature Importance Mapping** — Extracts feature importance weights from XGBoost and maps PCA components back to the most prominent TF-IDF vocabulary words.
* **Step 19 & 20: Detailed Metrics Export** — Calculates per-class Sensitivity, Specificity, positive predictive value (PPV), and negative predictive value (NPV).

---

## 📁 Project Structure & Outputs

Upon executing the script, an `outputs/` directory is automatically generated with the following layout:

```text
Sentiment_code/
├── main.py              # Main pipeline script
├── main.ipynb           # Jupyter Notebook version
├── README.md            # Project documentation (this file)
└── outputs/             # Generated during execution
    ├── logs/
    │   └── run_YYYYMMDD_HHMMSS.txt            # Console output logs
    ├── csv/
    │   ├── table1_original_class_distribution.csv
    │   ├── table2_adasyn_class_distribution.csv
    │   ├── table3_ablation_study.csv
    │   ├── table4_hyperparameter_summary.csv
    │   ├── table5_comprehensive_metrics.csv
    │   ├── table6_per_class_sp_sn_ppv_npv.csv
    │   ├── table7_final_summary.csv
    │   ├── table_baseline_comparison.csv
    │   └── table_xgb_pca_word_mapping.csv
    └── images/
        ├── fig01_vader_label_quality.png      # Score histograms and pie charts
        ├── fig02_score_distribution_per_class.png
        ├── fig03_wordclouds.png               # Visual word clouds
        ├── fig04_word_frequency.png           # Top 20 words bar plots
        ├── fig05_pca_variance.png             # Scree plot (PCA components)
        ├── fig06_class_distribution_comparison.png
        ├── fig07_ablation_study.png           # Pipeline comparisons
        ├── fig08_model_accuracy_comparison.png # Tuned models test accuracies
        ├── fig09_confusion_matrices_all.png
        ├── fig10_xgb_confusion_matrix.png     # Best classifier detail
        ├── fig11_roc_curves_all.png           # ROC graphs
        ├── fig12_pr_curves_all.png            # Precision-Recall curves
        ├── fig13_xgb_feature_importance_pca.png
        └── fig14_xgb_classification_report_heatmap.png
```

---

## 🛠️ Prerequisites & Installation

To run this pipeline locally, you need Python installed on your system (Python 3.8+ recommended). 

The script is self-initializing and will automatically attempt to install missing dependencies via `pip` on startup. However, you can manually install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost catboost imbalanced-learn nltk wordcloud tabulate scipy
```

---

## 🚀 How to Run

1. Place the dataset CSV file (`bangladeshi_all_engish_newspapers_daily_news_combined_dataset.csv`) in the same root directory as `main.py`.
2. Run the script from your terminal:
   ```bash
   python main.py
   ```
3. Check the command line for progress updates. Once completed, browse the generated tables in `outputs/csv/` and figures in `outputs/images/`.

---

## 🔍 Key Pipeline Features Highlight

### 🧪 Ablation Study Configuration
The ablation study validates if every block of our pipeline actively contributes to the final test accuracy. We compare:
1. **TF-IDF only** (No PCA, No ADASYN)
2. **TF-IDF + PCA** (No ADASYN)
3. **TF-IDF + ADASYN** (No PCA)
4. **TF-IDF + PCA + ADASYN** (Full Pipeline)

### 📈 Evaluated Models
* **Decision Tree** (Tuned)
* **Random Forest** (Tuned)
* **AdaBoost** (Baseline)
* **Gradient Boosting** (Tuned)
* **CatBoost** (Tuned)
* **XGBoost** (Tuned - *Best Performing*)
