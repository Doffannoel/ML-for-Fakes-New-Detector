import joblib
import re
import string
from nltk.corpus import stopwords
import nltk

nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)

# Load model & vectorizer
tfidf = joblib.load("tfidf_vectorizer.joblib")
model = joblib.load("fake_news_model.joblib")

# Contoh input
headline = "BREAKING: Government officially confirms new economic policy"

cleaned = clean_text(headline)
vector = tfidf.transform([cleaned])

prediction = model.predict(vector)[0]
proba = model.predict_proba(vector)[0]

print("Headline :", headline)
print("Prediction:", "REAL" if prediction == 1 else "FAKE")
print("Prob Fake:", round(proba[0], 4))
print("Prob Real:", round(proba[1], 4))
