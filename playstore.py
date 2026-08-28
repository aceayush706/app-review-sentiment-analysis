import re
import pandas as pd
from google_play_scraper import search, reviews, Sort

app_name = input("Enter app name or package id:")

if "." in app_name and " " not in app_name:
    app_id = app_name
else:
    result = search(app_name, n_hits=5)
    app_id = None
    for item in result:
        if item.get("appId"):
            app_id = item["appId"]
            print("Using app:", item["title"], app_id)
            break
    if app_id is None:
        raise ValueError("Could not find a valid app for: " + app_name)

result, continuation_tokens = reviews(
    app_id,
    lang="en",
    country="in",
    sort=Sort.NEWEST,
    count=3000
)
print("Result Fetched:", len(result))
if len(result) == 0:
    raise ValueError("No reviews returned. Check app_id, or try a different country/lang.")

df = pd.DataFrame(result)[["userName", "score", "content", "at"]]
df.rename(columns={"score": "rating", "content": "review"}, inplace=True)
print("DATASET:\n", df)
df.to_csv("raw_reviews.csv", index=False)
print(df.isnull())
print(df.isnull().sum().sum())
df.dropna(subset=["review"], inplace=True)

df["at"] = pd.to_datetime(df["at"])
df["year"] = df["at"].dt.year
df["month"] = df["at"].dt.month
df.drop(columns=["at"], inplace=True)

def get_sentiment(rating):
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"

df["sentiment"] = df["rating"].apply(get_sentiment)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_review"] = df["review"].apply(clean_text)
df = df[df["clean_review"].str.len() > 0]

target_column = "sentiment"
print("Target Column =", target_column)

X = df["clean_review"]
y = df[target_column]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("Model Trained Successfully!")

import joblib
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
print("Files Saved Successfully")
print("sentiment_model.pkl")
print("tfidf_vectorizer.pkl")

accuracy = model.score(X_test_vec, y_test)

from sklearn.metrics import classification_report, confusion_matrix
print("Model Accuracy:", accuracy)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred, labels=["negative", "neutral", "positive"]))

sample = df.sample(5, random_state=1)
sample_vec = tfidf.transform(sample["clean_review"])
sample_pred = model.predict(sample_vec)

for text, rating, pred in zip(sample["review"], sample["rating"], sample_pred):
    print("\nReview:", text)
    print("Predicted:", pred)