import re
import string
import warnings
warnings.filterwarnings("ignore")

import pandas as pd


import nltk
from nltk.corpus import stopwords


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


import joblib

FAKE_PATH = "News_dataset/Fake.csv"
TRUE_PATH = "News_dataset/True.csv"

fake_df = pd.read_csv(FAKE_PATH)
true_df = pd.read_csv(TRUE_PATH)

print("Fake shape:", fake_df.shape)
print("True shape:", true_df.shape)
print("\nFake columns:", list(fake_df.columns))
print("True columns:", list(true_df.columns))


fake_df["label"] = 0
true_df["label"] = 1



def get_headline_col(df):
    if "title" in df.columns:
        return "title"
    elif "headline" in df.columns:
        return "headline"
    elif "text" in df.columns:
        return "text"
    else:
        raise ValueError("No suitable text column found. Expected one of: title/headline/text")

headline_col_fake = get_headline_col(fake_df)
headline_col_true = get_headline_col(true_df)


fake_df = fake_df[[headline_col_fake, "label"]].rename(columns={headline_col_fake: "headline"})
true_df = true_df[[headline_col_true, "label"]].rename(columns={headline_col_true: "headline"})


df = pd.concat([fake_df, true_df], axis=0).reset_index(drop=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nMerged dataset shape:", df.shape)
print(df.head())


df["headline"] = df["headline"].fillna("")





nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))




def clean_text(text: str) -> str:
    
    text = text.lower()

    
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)

    
    text = text.translate(str.maketrans("", "", string.punctuation))

    
    text = re.sub(r"[^a-z\s]", " ", text)

    
    text = re.sub(r"\s+", " ", text).strip()

    
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)

df["clean_headline"] = df["headline"].apply(clean_text)

print("\nExample BEFORE:", df["headline"].iloc[0])
print("Example AFTER :", df["clean_headline"].iloc[0])




X = df["clean_headline"].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain size:", len(X_train), "Test size:", len(X_test))




tfidf = TfidfVectorizer(
    max_features=20000,     
    ngram_range=(1, 2),     
    min_df=2
)

X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

print("TF-IDF Train shape:", X_train_vec.shape)



logreg = LogisticRegression(max_iter=2000)
logreg.fit(X_train_vec, y_train)
y_pred_lr = logreg.predict(X_test_vec)

acc_lr = accuracy_score(y_test, y_pred_lr)
print("\n[LogReg] Accuracy:", round(acc_lr, 4))
print("\n[LogReg] Classification Report:\n", classification_report(y_test, y_pred_lr))
print("[LogReg] Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))


nb = MultinomialNB()
nb.fit(X_train_vec, y_train)
y_pred_nb = nb.predict(X_test_vec)

acc_nb = accuracy_score(y_test, y_pred_nb)
print("\n[NaiveBayes] Accuracy:", round(acc_nb, 4))
print("\n[NaiveBayes] Classification Report:\n", classification_report(y_test, y_pred_nb))
print("[NaiveBayes] Confusion Matrix:\n", confusion_matrix(y_test, y_pred_nb))


best_model = logreg if acc_lr >= acc_nb else nb
best_name = "LogReg" if acc_lr >= acc_nb else "NaiveBayes"
best_acc = max(acc_lr, acc_nb)

print(f"\n✅ Best model: {best_name} with accuracy {best_acc:.4f}")




def predict_headline(headline: str):
    cleaned = clean_text(headline)
    vec = tfidf.transform([cleaned])
    pred = best_model.predict(vec)[0]
    proba = None

    
    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(vec)[0]  
    label_str = "REAL (1)" if pred == 1 else "FAKE (0)"

    return {
        "headline": headline,
        "cleaned": cleaned,
        "prediction": label_str,
        "prob_fake": float(proba[0]) if proba is not None else None,
        "prob_real": float(proba[1]) if proba is not None else None,
    }

samples = [
    "Government confirms new economic stimulus package for 2026",
    "SHOCKING! Celebrity reveals secret cure doctors don't want you to know!!!",
]

print("\n--- Sample Predictions ---")
for s in samples:
    out = predict_headline(s)
    print("\nHeadline:", out["headline"])
    print("Cleaned :", out["cleaned"])
    print("Pred    :", out["prediction"])
    if out["prob_fake"] is not None:
        print("P(fake) :", round(out["prob_fake"], 4), "| P(real):", round(out["prob_real"], 4))




joblib.dump(tfidf, "tfidf_vectorizer.joblib")
joblib.dump(best_model, "fake_news_model.joblib")
print("\n💾 Saved: tfidf_vectorizer.joblib, fake_news_model.joblib")



