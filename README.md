# SMS-Email-Spam-Detection
This project builds and evaluates a machine learning model to classify SMS messages as Spam or Ham (legitimate). It demonstrates data preprocessing, exploratory data analysis (EDA), feature extraction, and model building using natural language processing (NLP) techniques.

# Project Overview

**Objective:** Classify SMS and email messages as **Spam** or **Ham** (legitimate) using NLP and machine learning.

**Approach:**
* Data Cleaning and Deduplication
* Exploratory Data Analysis (EDA)
* Text Preprocessing and Feature Engineering (TF-IDF with unigrams & bigrams, plus character and digit counts)
* Model Building and Benchmarking across Multiple ML Algorithms
* Interactive Testing with a Streamlit Web App

# Technologies Used

* **Language:** Python 3
* **Data & Numerical Processing:** `pandas`, `numpy`, `scipy`
* **NLP & Feature Extraction:** `nltk` (tokenization, stopwords, Porter Stemming), `scikit-learn` (`TfidfVectorizer`, `LabelEncoder`, `train_test_split`)
* **Visualization:** `matplotlib`, `seaborn`, `wordcloud`
* **Models Evaluated:** Naive Bayes (`MultinomialNB`, `BernoulliNB`, `GaussianNB`), `LinearSVC`, `LogisticRegression`, and `RandomForestClassifier`
* **Web UI & Serialization:** `streamlit`, `pickle`

# Dataset
Source: UCI Machine Learning Repository - SMS Spam Collection

Description: The dataset contains 5,572 SMS messages tagged as either 'ham' (legitimate) or 'spam'.

Attributes:

label: 'ham' or 'spam'

message: Text content of the SMS

# Key Steps
### 1. Data Loading and Cleaning
* Load `spam.csv` with `pandas` and drop unused columns (`Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`).
* Rename columns to `target` and `text`, encode labels (`ham` → `0`, `spam` → `1`), and remove duplicate messages.

### 2. Exploratory Data Analysis (EDA)
* Check class balance (`ham` vs. `spam`) and correlation across numeric features.
* Compare character count, word count, sentence count, and digit count distributions using summary statistics, histograms, heatmaps, and word clouds.

### 3. Text Preprocessing and Feature Engineering
* Normalize text by lowercasing, tokenizing with `nltk`, filtering to alphanumeric tokens, removing stopwords and punctuation, and applying Porter Stemming.
* Split the data using a stratified 80/20 train-test split, extract unigram and bigram TF-IDF features (`ngram_range=(1, 2)`, `max_features=3500`), and stack scaled character and digit count features.

### 4. Model Building, Benchmarking, and UI Testing
* Train and compare `MultinomialNB`, `BernoulliNB`, `GaussianNB`, `LinearSVC`, `LogisticRegression`, and `RandomForestClassifier` using Accuracy, Precision, Recall, and F1-Score.
* Save the serialized model, TF-IDF vectorizer, and benchmark table (`model.pkl`, `vectorizer.pkl`, `model_comparison.pkl`), and test live inputs through the Streamlit app (`app.py`)
  
## Results

* **Feature & EDA Takeaways:** Spam messages tend to be longer and contain significantly more digits than ham messages, and combining unigram + bigram TF-IDF features (`max_features=3500`) with character and digit counts gives classifiers stronger signals than word counts alone.
* **Multi-Model Comparison:** Benchmarked `MultinomialNB` (`alpha=0.2`), `BernoulliNB`, `GaussianNB`, `LinearSVC`, `LogisticRegression`, and `RandomForestClassifier` across Accuracy, Precision, Recall, and F1-Score on a stratified 80/20 split.
* **Selection & Trade-Offs:** Evaluated precision alongside accuracy and F1 so legitimate ham messages are not wrongly blocked, while keeping `MultinomialNB` (`alpha=0.2`) as a fast, lightweight choice for the Streamlit web app and noting how ensemble/linear models (`RandomForest`, `LinearSVC`, `BernoulliNB`) compare on test metrics[cite: 1, 2, 3, 35, 36, 37].

##  How to Use It

### Required Tools & Libraries
* **Python 3** (3.10+ recommended)
* **Python Packages:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `nltk`, `matplotlib`, `seaborn`, `wordcloud`, `streamlit`
