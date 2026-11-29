import pickle
import string
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from scipy.sparse import csr_matrix, hstack

# Set up the web page title, icon, and wide layout
st.set_page_config(page_title="SMS & Email Spam Classifier", page_icon="📩", layout="wide")


# Download required NLTK data once and cache it so the app runs fast
@st.cache_resource
def setup_nltk():
    for pkg in ["punkt", "punkt_tab", "stopwords"]:
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    ps = PorterStemmer()
    stop_words = set(stopwords.words("english"))
    return ps, stop_words


ps, stop_words = setup_nltk()


# Clean and stem the user's message (exact same steps used during model training)
def transform_text(text):
    text = text.lower()  # 1. Convert to lowercase
    tokens = nltk.word_tokenize(text)  # 2. Split text into individual words

    # 3. Keep only letters/numbers (removes punctuation & special characters)
    alnum_words = []
    for word in tokens:
        if word.isalnum():
            alnum_words.append(word)

    # 4. Remove common English stopwords (like 'is', 'the', 'and')
    filtered_words = []
    for word in alnum_words:
        if word not in stop_words and word not in string.punctuation:
            filtered_words.append(word)

    # 5. Reduce words to their root form using PorterStemmer (e.g. 'winning' -> 'win')
    stemmed_words = []
    for word in filtered_words:
        stemmed_words.append(ps.stem(word))

    return " ".join(stemmed_words)


# Load our saved TF-IDF vectorizer, trained Naive Bayes model, and comparison table
@st.cache_resource
def load_models():
    tfidf = pickle.load(open("vectorizer.pkl", "rb"))
    mnb = pickle.load(open("model.pkl", "rb"))
    try:
        results_df = pickle.load(open("model_comparison.pkl", "rb"))
    except FileNotFoundError:
        results_df = None
    return tfidf, mnb, results_df


tfidf, mnb, results_df = load_models()

# Sidebar showing project summary and the ML model comparison table
with st.sidebar:
    st.header("Model Details")
    st.write("**Final Model:** Multinomial Naive Bayes (`alpha=0.2`)")
    st.write("**Text Features:** TF-IDF (`ngram_range=(1, 2)`, `max_features=3500`)")
    st.write("**Extra Features:** Character count & digit count")

    if results_df is not None:
        st.divider()
        st.subheader("Models Compared")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

# Main page header
st.title("📩 SMS & Email Spam Classifier")
st.write("Test a message below to check whether it is **Spam** or **Ham**.")

# Three quick-test buttons to fill the text box with sample messages during demo
col1, col2, col3 = st.columns(3)
if col1.button("Sample Spam", use_container_width=True):
    st.session_state["sms_input"] = (
        "FREE entry in 2 a wkly comp to win FA Cup final tkts! "
        "Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's"
    )
if col2.button("Sample Scam / Link", use_container_width=True):
    st.session_state["sms_input"] = (
        "URGENT! Claim your FREE cash prize of 2000 pounds today! "
        "Text CLAIM to 83355 or click http://win-prize-now.com before 08719181503 expires."
    )
if col3.button("Sample Ham", use_container_width=True):
    st.session_state["sms_input"] = "Hey, are we still on for evening practice at 5?"

# Text box where the user types or pastes the SMS/Email
input_sms = st.text_area(
    "Enter SMS or Email message:",
    value=st.session_state.get("sms_input", ""),
    height=130,
)

# Run prediction when the user clicks the Predict button
if st.button("Predict", type="primary", use_container_width=True):
    if input_sms.strip() == "":
        st.warning("Please type or paste a message first.")
    else:
        # Step 1: Clean and stem the input text
        transformed_sms = transform_text(input_sms)

        # Step 2: Count characters and digits in the original message
        num_chars = len(input_sms)
        num_digits = sum(ch.isdigit() for ch in input_sms)

        # Step 3: Convert cleaned text into TF-IDF numbers
        tfidf_vec = tfidf.transform([transformed_sms])

        # Step 4: Attach scaled character count & digit count if the model was trained with them
        if mnb.n_features_in_ == tfidf_vec.shape[1] + 2:
            char_feature = csr_matrix([[num_chars / 200.0]])
            digit_feature = csr_matrix([[num_digits / 20.0]])
            final_vec = hstack([tfidf_vec, char_feature, digit_feature]).tocsr()
        else:
            final_vec = tfidf_vec

        # Step 5: Get prediction (1 = Spam, 0 = Ham) and probability scores
        prediction = mnb.predict(final_vec)[0]
        probs = mnb.predict_proba(final_vec)[0]

        # Step 6: Show the result clearly on screen
        st.divider()
        if prediction == 1:
            st.error(f"### Spam (`{probs[1] * 100:.2f}%` confidence)")
        else:
            st.success(f"### Not Spam / Ham (`{probs[0] * 100:.2f}%` confidence)")

        # Display character and digit counts side by side
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Characters", num_chars)
        metric_col2.metric("Digits", num_digits)

        # Expandable section showing how the model processed the message
        with st.expander("See Preprocessed Text & Top Trigger Terms"):
            st.write("**Transformed Text:**")
            st.code(transformed_sms if transformed_sms else "[Empty after cleaning]")

            # Find which words/bigrams in this message pushed it toward Spam or Ham
            feature_names = np.array(tfidf.get_feature_names_out())
            active_idx = tfidf_vec.nonzero()[1]

            if len(active_idx) > 0:
                score_diff = mnb.feature_log_prob_[1, active_idx] - mnb.feature_log_prob_[0, active_idx]
                top_idx = np.argsort(score_diff)[::-1][:6]

                top_words = []
                for i in top_idx:
                    word = feature_names[active_idx[i]]
                    label = "Spam" if score_diff[i] > 0 else "Ham"
                    top_words.append(f"{word} ({label})")

                st.write("**Top Terms in This Message:**", ", ".join(top_words))