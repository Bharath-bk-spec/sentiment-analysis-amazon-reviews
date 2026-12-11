import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬", layout="wide")

BASE = Path(__file__).parent
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

PURPLE, PINK, GREEN, AMBER, ROSE = "#5B3BD6", "#EC6AA8", "#2FB58C", "#F08A24", "#E5484D"
SENT_COLOR = {"Positive": GREEN, "Neutral": AMBER, "Negative": ROSE}
SENT_ICON = {"Positive": "😊", "Neutral": "😐", "Negative": "😠"}

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 1.5rem; max-width: 1150px;}
    .hero {background: linear-gradient(120deg, #1E1B4B 0%, #5B3BD6 100%);
           padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 22px;}
    .hero h1 {color: white; margin: 0; font-size: 2rem;}
    .hero p {color: #D8D2F7; margin: 6px 0 0 0; font-size: 1rem;}
    .card {background: white; border-radius: 16px; padding: 22px 24px;
           box-shadow: 0 2px 14px rgba(60,40,160,0.10); margin-bottom: 14px;}
    .result-label {font-size: 0.85rem; color: #6B7280; text-transform: uppercase; letter-spacing: .05em;}
    .result-value {font-size: 2.2rem; font-weight: 700; margin: 2px 0;}
    .result-conf {color: #4B5675; font-size: 0.95rem;}
    .chip {display: inline-block; background: #EEEAFD; color: #3B2F9E; padding: 4px 12px;
           border-radius: 999px; margin: 3px 4px 3px 0; font-size: 0.88rem; font-weight: 600;}
    .section-title {font-size: 1.05rem; font-weight: 700; color: #1E1B4B; margin: 4px 0 8px 0;}
    div[data-testid="stMetric"] {background: white; border-radius: 14px; padding: 14px 18px;
           box-shadow: 0 2px 14px rgba(60,40,160,0.10);}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.pkl"), joblib.load(BASE / "tfidf.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "insights.csv")


model, tfidf = load_model()
feature_names = tfidf.get_feature_names_out()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = text.replace("won't", "will not").replace("can't", "can not")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(
        lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 1
    )


def top_words(vec, class_index, k=6):
    contrib = vec.tocsr().multiply(model.coef_[class_index]).tocoo()
    pairs = sorted(zip(contrib.data, contrib.col), reverse=True)
    return [feature_names[c] for d, c in pairs[:k] if d > 0]


EXAMPLES = {
    "Positive example": "Absolutely love this coffee. Rich flavor, arrived fresh, and I will definitely buy it again!",
    "Negative example": "Total waste of money. It arrived stale, the box was damaged and the taste was awful.",
    "Mixed example": "The flavor is okay but the price is too high and the package was a bit crushed.",
}


def set_example(text):
    st.session_state["review_text"] = text


st.markdown(
    """
    <div class="hero">
        <h1>💬 Customer Review Sentiment Analyzer</h1>
        <p>Classify food product reviews as Positive, Neutral or Negative with TF-IDF and Logistic Regression.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Analyze a review", "Insights"])

with tab1:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.markdown('<div class="section-title">Try an example</div>', unsafe_allow_html=True)
        ex_cols = st.columns(len(EXAMPLES))
        for col, (name, text) in zip(ex_cols, EXAMPLES.items()):
            col.button(name, on_click=set_example, args=(text,), use_container_width=True)

        review = st.text_area(
            "Review text",
            key="review_text",
            height=170,
            placeholder="Type or paste a review, for example: The coffee arrived stale and the box was damaged...",
        )
        run = st.button("Analyze review", type="primary", use_container_width=True)

    with right:
        if run and review.strip():
            vec = tfidf.transform([clean_text(review)])
            probs = pd.Series(model.predict_proba(vec)[0], index=model.classes_)
            label = probs.idxmax()
            color = SENT_COLOR[label]
            class_index = list(model.classes_).index(label)

            st.markdown(
                f"""
                <div class="card" style="border-left: 6px solid {color};">
                    <div class="result-label">Predicted sentiment</div>
                    <div class="result-value" style="color:{color};">{SENT_ICON[label]} {label}</div>
                    <div class="result-conf">Confidence: {probs.max():.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-title">Probability by class</div>', unsafe_allow_html=True)
            for cls in ["Positive", "Neutral", "Negative"]:
                st.write(f"**{cls}**  {probs[cls]:.1%}")
                st.progress(float(probs[cls]))

            words = top_words(vec, class_index)
            if words:
                st.markdown('<div class="section-title">Words that drove this prediction</div>', unsafe_allow_html=True)
                st.markdown("".join(f'<span class="chip">{w}</span>' for w in words), unsafe_allow_html=True)
        else:
            st.markdown(
                """
                <div class="card" style="text-align:center; color:#6B7280;">
                    <div style="font-size:2.4rem;">📝</div>
                    <div class="section-title" style="margin-top:6px;">No review analysed yet</div>
                    Pick an example or type your own, then click <b>Analyze review</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    data = load_data()
    neg_pct = (data["Sentiment"] == "Negative").mean() * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviews analysed", f"{len(data):,}")
    m2.metric("Negative reviews", f"{neg_pct:.1f}%")
    m3.metric("Macro F1 (best model)", "0.65")
    m4.metric("Negative recall", "75%", delta="+34 pts vs VADER")

    st.write("")
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown('<div class="section-title">Sentiment distribution</div>', unsafe_allow_html=True)
        counts = data["Sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"])
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.bar(counts.index, counts.values, color=[SENT_COLOR[s] for s in counts.index])
        ax.set_ylabel("Reviews")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    with c2:
        st.markdown('<div class="section-title">Negative share by year (%)</div>', unsafe_allow_html=True)
        yearly = data.groupby(["Year", "Sentiment"]).size().unstack(fill_value=0)
        total = yearly.sum(axis=1)
        keep = total[total >= 200].index
        share = (yearly.loc[keep, "Negative"] / total[keep] * 100).round(1)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.bar(share.index.astype(str), share.values, color=PINK)
        ax.set_ylabel("%")
        ax.tick_params(axis="x", rotation=45)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    c3, c4 = st.columns(2, gap="large")

    with c3:
        st.markdown('<div class="section-title">Complaint themes in negative reviews (approx.)</div>', unsafe_allow_html=True)
        themes = pd.Series(
            {"Taste / flavor": 47, "Packaging / damage": 23.5, "Price / value": 22.5,
             "Quality / freshness": 19, "Delivery / shipping": 15.5}
        ).sort_values()
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.barh(themes.index, themes.values, color=PURPLE)
        ax.set_xlabel("% of negative reviews")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    with c4:
        st.markdown('<div class="section-title">Model comparison (20,000 test reviews)</div>', unsafe_allow_html=True)
        comp = pd.DataFrame(
            {
                "Model": ["VADER (baseline)", "TF-IDF + Logistic Regression"],
                "Accuracy": [0.796, 0.812],
                "Macro F1": [0.471, 0.651],
                "Negative recall": [0.408, 0.751],
            }
        ).set_index("Model")
        st.table(comp.style.format("{:.3f}"))
        st.caption("Keyword-based theme estimates. Accuracy alone is misleading because about 78% of reviews are positive, so macro F1 is the fairer metric.")
