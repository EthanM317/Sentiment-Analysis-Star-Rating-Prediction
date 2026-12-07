
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

import os
import pickle

if __name__ == "__main__":

    # Ask the user to enter a review
    review = input("Enter a movie review: ")

    # Check if the model cache exists
    if not os.path.exists("model-NaiveBayes-RandomForest.cache"):
        print("model-NaiveBayes-RandomForest.cache does not exist. Did you forget to run the model training script first?")
        exit(0)

    # Load the cached models
    with open("model-NaiveBayes-RandomForest.cache", "rb") as file:
        cached_data = pickle.load(file)

    sentiment_model: Pipeline = cached_data["sentiment_model"]
    rating_model: RandomForestRegressor = cached_data["rating_model"]

    # Identify the positive sentiment class
    positive_index = list(sentiment_model.classes_).index("positive")

    # Predict positive sentiment probability
    prob = sentiment_model.predict_proba([review])[:, positive_index]

    # Predict the numerical rating using Random Forest
    rating = rating_model.predict(
        pd.DataFrame({
            "positive_probability": prob
        })
    )

    # Round and restrict the prediction to 1-10 stars
    rating = round(rating[0])
    rating = max(1, min(10, rating))

    print(f"\nProbable rating: {rating} out of 10 stars")
