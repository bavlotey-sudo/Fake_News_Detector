"""
Fake News Classifier - Streamlit web app
Bavneet | Programming in Python

Run:  streamlit run app.py
Needs the files created by the notebook (Fake_News_Classifier_Simple.ipynb):
    outputs/logistic_model.joblib
    outputs/tfidf_vectorizer.joblib
"""
import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# folder of this file, so the app works no matter where it is started from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(OUT_DIR, "logistic_model.joblib")
VEC_PATH = os.path.join(OUT_DIR, "tfidf_vectorizer.joblib")

st.set_page_config(page_title="Fake News Classifier", page_icon="📰", layout="wide")


# ---------- same cleaning functions as the notebook ----------
def remove_source_tag(text):
    return re.sub(r"^.{0,80}\(Reuters\)\s*-?\s*", "", text)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\breuters\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(VEC_PATH)


def predict(title, body, model, vec):
    content = clean_text(title + " " + remove_source_tag(body))
    X = vec.transform([content])
    p_real = float(model.predict_proba(X)[0][1])
    # contribution of each word = weight x TF-IDF value
    contrib = X.multiply(model.coef_[0]).tocoo()
    words = np.array(vec.get_feature_names_out())
    table = pd.DataFrame({"word": words[contrib.col], "effect": contrib.data})
    return p_real, table, len(content.split())


def example_real():
    st.session_state["title"] = "Senate passes budget bill, sends it to House"
    st.session_state["body"] = ("WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a budget bill, officials "
                                "said, sending the measure to the House of Representatives for a vote next week.")


def example_fake():
    st.session_state["title"] = "SHOCKING: You Won't Believe What They Are Hiding From You!!!"
    st.session_state["body"] = ("Wake up people! The media will never tell you this, but insiders are admitting the "
                                "truth. Share this before they delete it!!! Featured image via social media.")


def clear_text():
    st.session_state["title"] = ""
    st.session_state["body"] = ""


# ---------- header ----------
st.title("📰 Fake News Classifier")
st.caption("TF-IDF + Logistic Regression trained on the ISOT Fake and Real News dataset  |  "
           "PCTE Institute of Engineering & Technology  | Programming in Python")

if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
    model, vec = load_model()
else:
    st.warning("Model files were not found automatically. Upload the two files created by the notebook "
               "(they are in the `outputs` folder): **logistic_model.joblib** and **tfidf_vectorizer.joblib**.")
    up_model = st.file_uploader("1) logistic_model.joblib", type=["joblib"], key="up_model")
    up_vec = st.file_uploader("2) tfidf_vectorizer.joblib", type=["joblib"], key="up_vec")
    if up_model is None or up_vec is None:
        st.info("Run Fake_News_Classifier_Simple.ipynb first if you do not have these files yet.")
        st.stop()
    model, vec = joblib.load(up_model), joblib.load(up_vec)
    st.success("Model loaded from your uploaded files.")

tab1, tab2, tab3 = st.tabs(["🔍 Classify an article", "📊 Model results", "ℹ️ About"])

# ---------- tab 1: classify ----------
with tab1:
    st.write("Paste a news article below. The model estimates how much its **writing style** looks like "
             "real news or fake news in the training data.")
    c1, c2, c3 = st.columns([1, 1, 4])
    c1.button("Try real-style example", on_click=example_real)
    c2.button("Try fake-style example", on_click=example_fake)
    c3.button("Clear", on_click=clear_text)

    title = st.text_input("Headline (optional)", key="title")
    body = st.text_area("Article text", height=220, key="body",
                        placeholder="Paste the full article text here...")

    if st.button("Classify", type="primary"):
        if not (title.strip() or body.strip()):
            st.warning("Please enter some text first.")
        else:
            p_real, table, n_words = predict(title, body, model, vec)
            label = "Likely REAL" if p_real >= 0.5 else "Likely FAKE"
            confidence = p_real if p_real >= 0.5 else 1 - p_real

            left, right = st.columns(2)
            with left:
                if p_real >= 0.5:
                    st.success(f"### ✅ {label}")
                else:
                    st.error(f"### ⚠️ {label}")
                st.metric("Probability real", f"{p_real:.1%}")
                st.metric("Probability fake", f"{1 - p_real:.1%}")
                st.progress(p_real, text="0% = fake-looking        100% = real-looking")
            with right:
                st.write("**Words that influenced this result**")
                if table.empty:
                    st.info("None of the words were recognised by the model, so the result is unreliable.")
                else:
                    pos = table.sort_values("effect", ascending=False).head(8)
                    neg = table.sort_values("effect").head(8)
                    a, b = st.columns(2)
                    a.write("Towards **real**")
                    a.dataframe(pos[pos.effect > 0].set_index("word").round(3))
                    b.write("Towards **fake**")
                    b.dataframe(neg[neg.effect < 0].set_index("word").round(3))

            if n_words < 30:
                st.warning("This text is very short (under 30 words after cleaning), so the estimate is weak.")
            elif confidence < 0.65:
                st.info("The model is not very sure about this article.")
            st.caption("⚠️ This is a style-based estimate, not a fact-check. Always verify important news with "
                       "trusted sources.")

# ---------- tab 2: results ----------
with tab2:
    st.subheader("Evaluation results from the notebook")
    for fname, heading in [("model_comparison.csv", "Model comparison (test set)"),
                           ("cross_validation.csv", "5-fold cross-validation (F1)"),
                           ("leakage_comparison.csv", "Effect of removing the (Reuters) tag"),
                           ("cleaning_summary.csv", "Data cleaning summary")]:
        path = os.path.join(OUT_DIR, fname)
        if os.path.exists(path):
            st.write(f"**{heading}**")
            st.dataframe(pd.read_csv(path), hide_index=True)

    fig_dir = os.path.join(OUT_DIR, "figures")
    if os.path.isdir(fig_dir):
        st.subheader("Charts")
        for f in sorted(os.listdir(fig_dir)):
            if f.lower().endswith(".png"):
                st.image(os.path.join(fig_dir, f), caption=f.replace("_", " ").replace(".png", ""))

# ---------- tab 3: about ----------
with tab3:
    st.markdown("""
**How it works**
1. The text is cleaned (lower case, links, numbers and symbols removed, source tag removed).
2. TF-IDF turns the text into numbers (single words and word pairs).
3. Logistic Regression gives the probability that the article is real.

**Dataset:** ISOT Fake News Dataset (Ahmed, Traore and Saad, 2017), Kaggle: `clmentbisaillon/fake-and-real-news-dataset`.

**Limitations**
- The model learns the *writing style* of the dataset's sources (Reuters vs. unreliable websites). It cannot verify facts.
- The data is mostly US political news from 2015 to 2018. Results may be worse on other topics, years or languages.
- Very high test scores do not mean the same accuracy in the real world.

**Created By:** Bavneet
""")
