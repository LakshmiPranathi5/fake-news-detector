# 📰 Fake News Detector

A machine learning web app that classifies news articles as **Real** or **Fake**.

🔗 **Live demo:** https://fake-news-detector-22sqg5mg87q4hrtqkj3uwk.streamlit.app

## How it works
1. Text cleaning (lowercase, remove symbols and stopwords) using NLTK
2. TF-IDF vectorization (5000 features)
3. Logistic Regression classifier
4. Streamlit web app for predictions

## Dataset
Fake and Real News Dataset from Kaggle (44,898 articles).

## Results
Accuracy: 98.9% on the test set (80/20 split)

## Tech stack
Python, pandas, scikit-learn, NLTK, Streamlit

## Limitations
Trained on English, mostly US political news from 2016-2017, so it may be less accurate on other topics.
