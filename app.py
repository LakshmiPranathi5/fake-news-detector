import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def clean_text(text):
    text = str(text)
    text = re.sub(r'^.{0,120}?\(Reuters\)\s*-?\s*', '', text)
    text = text.lower().replace("reuters", "")
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

st.title("📰 Fake News Detector")
st.caption("Predicts whether an article is written in the style of real or fake news.")
news = st.text_area("Paste news article here:", height=250)

if st.button("Check"):
    if news.strip() == "":
        st.warning("Please enter some text.")
    else:
        vec = vectorizer.transform([clean_text(news)])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0].max()
        if pred == 1:
            st.success(f"✅ Real News ({prob:.0%} confidence)")
        else:
            st.error(f"❌ Fake News ({prob:.0%} confidence)")
