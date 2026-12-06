
import pandas as pd
import numpy as np
import pickle

from pathlib import Path

from scipy.stats import pearsonr

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error
)


# --------------------------------------------------
# Root directory and file paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

SENTIMENT_DATA_FILE = ROOT_DIR / "IMDB-Dataset.csv"
RATING_DATA_FILE = ROOT_DIR / "imdb_ratings.csv"

MODEL_FILE = ROOT_DIR / "model-NaiveBayes-RandomForest.cache"

SENTIMENT_OUTPUT_FILE = ROOT_DIR / "naive_bayes_random_forest_sensitivity.csv"
RATING_OUTPUT_FILE = ROOT_DIR / "random_forest_sensitivity.csv"


# --------------------------------------------------
# Load cached models
# --------------------------------------------------

print("Loading cached models...", flush=True)

with open(MODEL_FILE, "rb") as file:
    cached_data = pickle.load(file)

sentiment_model = cached_data["sentiment_model"]
rating_model = cached_data["rating_model"]

best_sentiment_params = cached_data["best_sentiment_params"]
best_rating_params = cached_data["best_rating_params"]


# --------------------------------------------------
# Load sentiment dataset
# --------------------------------------------------

print("Loading sentiment dataset...", flush=True)

sentiment_df = pd.read_csv(SENTIMENT_DATA_FILE)

sentiment_df = sentiment_df.sample(
    n=20000,
    random_state=17
).reset_index(drop=True)

X_sentiment = sentiment_df["review"].fillna("")
y_sentiment = sentiment_df["sentiment"].str.lower()


# --------------------------------------------------
# Split sentiment dataset: 70/20/10
# --------------------------------------------------

X_sentiment_train, X_sentiment_temp, y_sentiment_train, y_sentiment_temp = train_test_split(
    X_sentiment,
    y_sentiment,
    test_size=0.30,
    random_state=17,
    stratify=y_sentiment
)

X_sentiment_tune, X_sentiment_test, y_sentiment_tune, y_sentiment_test = train_test_split(
    X_sentiment_temp,
    y_sentiment_temp,
    test_size=1/3,
    random_state=17,
    stratify=y_sentiment_temp
)


# --------------------------------------------------
# Sentiment hyperparameter sensitivity analysis
# --------------------------------------------------

print("\nTesting Naive Bayes sentiment hyperparameters...", flush=True)

sentiment_param_values = {
    "classifier__alpha": [
        0.001,
        0.01,
        0.1,
        1.0,
        10.0
    ],

    "vectorizer__max_features": [
        1000,
        5000,
        10000,
        15000,
        20000
    ],

    "vectorizer__ngram_range": [
        (1, 1),
        (1, 2),
        (1, 3)
    ],

    "vectorizer__min_df": [
        1,
        3,
        5,
        7,
        10
    ],

    "classifier__fit_prior": [
        True,
        False
    ]
}


sentiment_results = []

for parameter, values in sentiment_param_values.items():

    print(f"\nTesting {parameter}...", flush=True)

    for value in values:

        params = best_sentiment_params.copy()
        params[parameter] = value

        model = Pipeline([
            ("vectorizer", CountVectorizer(
                max_features=params["vectorizer__max_features"],
                ngram_range=params["vectorizer__ngram_range"],
                min_df=params["vectorizer__min_df"]
            )),

            ("classifier", MultinomialNB(
                alpha=params["classifier__alpha"],
                fit_prior=params["classifier__fit_prior"]
            ))
        ])

        model.fit(
            X_sentiment_train,
            y_sentiment_train
        )

        predictions = model.predict(X_sentiment_test)

        accuracy = accuracy_score(
            y_sentiment_test,
            predictions
        )

        sentiment_results.append({
            "Parameter": parameter,
            "Value": str(value),
            "Accuracy": accuracy
        })

        print(
            f"{parameter} = {value}: Accuracy = {accuracy:.4f}",
            flush=True
        )


sentiment_results_df = pd.DataFrame(sentiment_results)

sentiment_results_df.to_csv(
    SENTIMENT_OUTPUT_FILE,
    index=False
)

print(
    f"\nSentiment sensitivity results saved to: {SENTIMENT_OUTPUT_FILE}",
    flush=True
)


# --------------------------------------------------
# Load rating dataset
# --------------------------------------------------

print("\nLoading rating dataset...", flush=True)

rating_df = pd.read_csv(RATING_DATA_FILE)

rating_df = rating_df.sample(
    n=40000,
    random_state=12
).reset_index(drop=True)

X_rating = rating_df["review"].fillna("")
y_rating = rating_df["rating"]


# --------------------------------------------------
# Split rating dataset: 70/20/10
# --------------------------------------------------

X_rating_train, X_rating_temp, y_rating_train, y_rating_temp = train_test_split(
    X_rating,
    y_rating,
    test_size=0.30,
    random_state=12
)

X_rating_tune, X_rating_test, y_rating_tune, y_rating_test = train_test_split(
    X_rating_temp,
    y_rating_temp,
    test_size=1/3,
    random_state=12
)


# --------------------------------------------------
# Generate positive sentiment probabilities
# --------------------------------------------------

print("\nGenerating sentiment probabilities...", flush=True)

positive_index = list(sentiment_model.classes_).index("positive")

train_probabilities = sentiment_model.predict_proba(
    X_rating_train
)

test_probabilities = sentiment_model.predict_proba(
    X_rating_test
)

X_train_features = pd.DataFrame({
    "positive_probability": train_probabilities[:, positive_index]
})

X_test_features = pd.DataFrame({
    "positive_probability": test_probabilities[:, positive_index]
})


# --------------------------------------------------
# Random Forest regression hyperparameter sensitivity
# --------------------------------------------------

print("\nTesting Random Forest regression hyperparameters...", flush=True)

# These are the exact hyperparameters and candidate values
# used in the original Random Forest model's search space.

rating_param_values = {
    "n_estimators": [
        100,
        200,
        300
    ],

    "max_depth": [
        None,
        5,
        10,
        20
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}


rating_results = []

for parameter, values in rating_param_values.items():

    print(f"\nTesting {parameter}...", flush=True)

    for value in values:

        # Start with the original model's best parameters
        params = best_rating_params.copy()

        # Change only the parameter currently being tested
        params[parameter] = value

        # Create a new Random Forest using the modified parameters
        model = RandomForestRegressor(
            **params,
            random_state=12,
            n_jobs=-1
        )

        # Train using the rating training dataset
        model.fit(
            X_train_features,
            y_rating_train
        )

        # Predict ratings using the test dataset
        predictions = model.predict(X_test_features)

        # Calculate evaluation metrics
        mae = mean_absolute_error(
            y_rating_test,
            predictions
        )

        mse = mean_squared_error(
            y_rating_test,
            predictions
        )

        pearson = pearsonr(
            y_rating_test,
            predictions
        )[0]

        rating_results.append({
            "Parameter": parameter,
            "Value": str(value),
            "MAE": mae,
            "MSE": mse,
            "Pearson": pearson
        })

        print(
            f"{parameter} = {value}: "
            f"MAE = {mae:.4f}, "
            f"MSE = {mse:.4f}, "
            f"Pearson = {pearson:.4f}",
            flush=True
        )


# --------------------------------------------------
# Save Random Forest sensitivity results
# --------------------------------------------------

rating_results_df = pd.DataFrame(rating_results)

rating_results_df.to_csv(
    RATING_OUTPUT_FILE,
    index=False
)

print(
    f"\nRandom Forest sensitivity results saved to: {RATING_OUTPUT_FILE}",
    flush=True
)


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n========== SENTIMENT SENSITIVITY RESULTS ==========")
print(sentiment_results_df.to_string(index=False))

print("\n========== RANDOM FOREST SENSITIVITY RESULTS ==========")
print(rating_results_df.to_string(index=False))

print("\nSensitivity analysis complete!", flush=True)
