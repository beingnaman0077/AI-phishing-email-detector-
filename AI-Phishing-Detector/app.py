from flask import Flask, render_template, request
import os
import pickle

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd

# Create Flask app
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
DATA_PATH = os.path.join(BASE_DIR, "phishing.csv")


def load_or_train_model():
    """Load model/vectorizer from disk, or train and save if missing."""
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        with open(MODEL_PATH, "rb") as f:
            model_ = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer_ = pickle.load(f)
        return model_, vectorizer_

    # Train (mirrors train_model.py)
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    X = data["Email Text"].fillna("").astype(str)
    y = data["Email Type"].fillna("").astype(str)


    vectorizer_ = CountVectorizer()
    X_vectorized = vectorizer_.fit_transform(X)

    model_ = MultinomialNB()
    model_.fit(X_vectorized, y)

    # Persist for next runs
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer_, f)

    return model_, vectorizer_


model, vectorizer = load_or_train_model()


# Home route
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""

    if request.method == "POST":

        # Get user input
        email = request.form["email"]

        # Convert text to numbers
        data = vectorizer.transform([email])

        # Predict
        result = model.predict(data)

        # Show result
        if result[0] == "Phishing Email":
            prediction = "⚠️ Phishing Detected!"
        else:
            prediction = "✅ Safe Email"

    return render_template(
        "index.html",
        prediction=prediction
    )

# Run app
if __name__ == "__main__":
    app.run(debug=True)