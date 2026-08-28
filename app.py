from flask import Flask, render_template, request
import re
import pandas as pd

from google_play_scraper import Sort, reviews, search

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


app = Flask(__name__)


# ==========================================
# SENTIMENT FUNCTION
# ==========================================

def get_sentiment(rating):
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"


# ==========================================
# CLEAN REVIEW TEXT
# ==========================================

def clean_text(text):
    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# MAIN PIPELINE
# ==========================================

def run_pipeline(app_name):

    # ------------------------------------------
    # Resolve App ID
    # ------------------------------------------

    if "." in app_name and " " not in app_name:
        app_id = app_name

    else:
        search_result = search(app_name, n_hits=5)

        if not search_result:
            raise ValueError(
                "No app found for '" + app_name + "'"
            )

        app_id = search_result[0]["appId"]


    # ------------------------------------------
    # Scrape Reviews
    # ------------------------------------------

    result, continuation_token = reviews(
        app_id,
        lang="en",
        country="in",
        sort=Sort.NEWEST,
        count=500
    )

    if len(result) == 0:
        raise ValueError(
            "No reviews returned for this app"
        )


    # ------------------------------------------
    # Create DataFrame
    # ------------------------------------------

    df = pd.DataFrame(result)

    df = df[[
        "userName",
        "score",
        "content",
        "at"
    ]]

    df.rename(
        columns={
            "score": "rating",
            "content": "review"
        },
        inplace=True
    )

    df.dropna(
        subset=["review"],
        inplace=True
    )


    # ------------------------------------------
    # Create Sentiment
    # ------------------------------------------

    df["sentiment"] = df["rating"].apply(
        get_sentiment
    )

    df["clean_review"] = df["review"].apply(
        clean_text
    )

    df = df[
        df["clean_review"].str.len() > 0
    ]


    # ------------------------------------------
    # X and Y
    # ------------------------------------------

    X = df["clean_review"]
    y = df["sentiment"]


    # ------------------------------------------
    # Train Test Split
    # ------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


    # ------------------------------------------
    # TF-IDF
    # ------------------------------------------

    tfidf = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=2
    )

    X_train_vec = tfidf.fit_transform(X_train)

    X_test_vec = tfidf.transform(X_test)


    # ------------------------------------------
    # Train Model
    # ------------------------------------------

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    model.fit(
        X_train_vec,
        y_train
    )


    # ------------------------------------------
    # Evaluate Model
    # ------------------------------------------

    y_pred = model.predict(
        X_test_vec
    )

    accuracy = model.score(
        X_test_vec,
        y_test
    )

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )


    # ------------------------------------------
    # Sample Predictions
    # ------------------------------------------

    sample = df.sample(
        min(5, len(df)),
        random_state=1
    )

    sample_vec = tfidf.transform(
        sample["clean_review"]
    )

    sample_pred = model.predict(
        sample_vec
    )

    samples = list(
        zip(
            sample["review"],
            sample["rating"],
            sample_pred
        )
    )


    # ------------------------------------------
    # Return Results
    # ------------------------------------------

    return {
        "app_id": app_id,
        "total_reviews": len(df),
        "accuracy": round(accuracy * 100, 2),
        "report": report,
        "samples": samples
    }


# ==========================================
# FLASK HOME PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None

    if request.method == "POST":

        app_name = request.form.get(
            "app_name",
            ""
        ).strip()

        if not app_name:

            error = (
                "Please enter an app name "
                "or package id."
            )

        else:

            try:

                result = run_pipeline(
                    app_name
                )

            except Exception as e:

                error = str(e)


    return render_template(
        "index.html",
        result=result,
        error=error
    )


# ==========================================
# RUN FLASK APP
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)