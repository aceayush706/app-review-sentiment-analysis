# App Review Sentiment Analysis

A machine learning system that scrapes Google Play Store reviews and classifies them as **positive**, **negative**, or **neutral** using TF-IDF and Logistic Regression — helping developers understand user feedback at scale without manually reading through thousands of reviews.

## 🚀 Features

- Scrapes up to 3,000 recent reviews for any app using `google-play-scraper`
- Automatically labels sentiment based on star ratings (as ground truth for training)
- Cleans and preprocesses review text (lowercasing, URL removal, noise filtering)
- Converts text into features using **TF-IDF** (unigrams + bigrams)
- Trains a **Logistic Regression** classifier with class balancing to handle uneven sentiment distribution
- Saves the trained model and vectorizer for reuse without retraining

## 🛠️ Tech Stack

- Python
- `google-play-scraper` — for pulling review data
- `scikit-learn` — TF-IDF vectorization + Logistic Regression
- `joblib` — model persistence

## 📂 How It Works

1. **Scrape** — Pull reviews for a given app ID from the Play Store, sorted by newest (`playstore.py`).
2. **Label** — Reviews are bucketed into sentiment classes based on their star rating (≤2 stars = negative, 3 stars = neutral, >3 stars = positive).
3. **Clean** — Text is lowercased and stripped of URLs and non-letter characters.
4. **Vectorize** — Cleaned text is converted into numerical features using TF-IDF (max 8,000 features, unigrams + bigrams).
5. **Train** — A Logistic Regression model (with balanced class weights) learns to predict sentiment from these features.
6. **Save** — The trained model (`sentiment_model.pkl`) and vectorizer (`tfidf_vectorizer.pkl`) are saved for later predictions.
7. **Predict** — `app.py` loads the saved model and vectorizer to classify new reviews.

## ⚙️ Installation

```bash
git clone https://github.com/aceayush706/app-review-sentiment-analysis.git
cd app-review-sentiment-analysis
pip install -r requirements.txt
```

## ▶️ Usage

Scrape reviews and train the model:
```bash
python playstore.py
```

Run predictions using the trained model:
```bash
python app.py
```

## 📈 Example Output

| Review | Predicted Sentiment |
|---|---|
| "This app keeps crashing every time I open it" | Negative |
| "It's okay, does what it says" | Neutral |
| "Absolutely love this app, use it daily!" | Positive |

## 🔮 Future Improvements

- Add a Flask/Streamlit web interface for live predictions
- Experiment with deep learning models (LSTM, BERT) for improved accuracy
- Add support for multiple apps and comparative analysis

## 📄 License

This project is open source and available under the MIT License.
