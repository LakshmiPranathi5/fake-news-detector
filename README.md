# 📰 Fake News Detector

A machine learning web app that classifies news articles as **Real** or **Fake** based on writing style.

🔗 **Live demo:** https://fake-news-detector-22sqg5mg87q4hrtqkj3uwk.streamlit.app

## How it works

1. Text cleaning with NLTK (lowercase, remove symbols and stopwords)
2. Removed the "(Reuters)" tag from articles to reduce data leakage
3. TF-IDF vectorization (5000 features)
4. Logistic Regression classifier (deployed model)
5. Streamlit web app for predictions

## Dataset

Fake and Real News Dataset from Kaggle (44,898 articles).

## Model comparison (80/20 split)

| Model | Accuracy |
|---|---|
| Linear SVM | 98.88% |
| Random Forest | 98.71% |
| Logistic Regression | 98.47% |
| Naive Bayes | 92.98% |

## Limitations

- In the original dataset, almost all real articles contain "Reuters" (99.8% vs 1.3% in fake). I removed it and accuracy stayed similar, but the model still mostly learns **writing style** (for example words like "said", weekday names, "video", "image") rather than checking facts.
- Trained on English, mostly US political news from 2016-2017, so it may be less accurate on other topics.

## Tech stack

Python, pandas, scikit-learn, NLTK, Streamlit

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```
