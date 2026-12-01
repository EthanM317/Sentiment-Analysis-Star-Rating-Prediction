
import pandas as pd
import pickle
import numpy as np

from pathlib import Path

from scipy.stats import pearsonr

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error
)


# --------------------------------------------------
# File paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

RATING_DATASET = ROOT_DIR / "imdb_ratings.csv"

BASELINE_MODEL_FILE = ROOT_DIR / "model-baseline.cache"
NAIVE_BAYES_MODEL_FILE = ROOT_DIR / "model-NaiveBayes.cache"
VADER_MODEL_FILE = ROOT_DIR / "model-VADER.cache"

OUTPUT_FILE = ROOT_DIR / "three_model_comparison.csv"


# --------------------------------------------------
# Experiment settings
# --------------------------------------------------

RANDOM_SEEDS = [12, 17, 21, 42, 100]


# --------------------------------------------------
# Load cached models
# --------------------------------------------------

print("Loading cached models...", flush=True)

# TF-IDF + SVR
with open(BASELINE_MODEL_FILE, "rb") as file:
    baseline_model = pickle.load(file)

# Naive Bayes + Linear Regression
with open(NAIVE_BAYES_MODEL_FILE, "rb") as file:
    nb_data = pickle.load(file)

nb_sentiment_model = nb_data["sentiment_model"]
nb_rating_model = nb_data["rating_model"]

# VADER + Linear Regression
with open(VADER_MODEL_FILE, "rb") as file:
    vader_data = pickle.load(file)

vader_sentiment_model = vader_data["sentiment_model"]
vader_rating_model = vader_data["rating_model"]


# --------------------------------------------------
# Load rating dataset
# --------------------------------------------------

print("Loading rating dataset...", flush=True)

rating_df = pd.read_csv(RATING_DATASET)


# --------------------------------------------------
# Evaluation function
# --------------------------------------------------

def evaluate_model(model_name, predictions, actual):

    # Round predictions and restrict ratings to 1-10
    predictions = pd.Series(
        predictions
    ).round().clip(1, 10).astype(int)

    actual = np.asarray(actual)
    predicted = predictions.to_numpy()

    # Exact-match accuracy
    accuracy = accuracy_score(
        actual,
        predicted
    )

    # Within-1 accuracy
    within_1_accuracy = (
        np.abs(actual - predicted) <= 1
    ).mean()

    # Within-2 accuracy
    within_2_accuracy = (
        np.abs(actual - predicted) <= 2
    ).mean()

    # Regression metrics
    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    pearson = pearsonr(actual, predicted).statistic

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Within 1 Accuracy": within_1_accuracy,
        "Within 2 Accuracy": within_2_accuracy,
        "MAE": mae,
        "MSE": mse,
        "Pearson": pearson
    }


# --------------------------------------------------
# Run experiments using different random seeds
# --------------------------------------------------

all_results = []

for seed in RANDOM_SEEDS:

    print(f"\n========== RANDOM SEED {seed} ==========", flush=True)

    # Sample 40,000 reviews using the current seed
    sample_df = rating_df.sample(
        n=40000,
        random_state=seed
    )

    X_rating = sample_df["review"].fillna("")
    y_rating = sample_df["rating"]

    # Split into 90% training and 10% testing
    X_rating_train, X_rating_test, y_rating_train, y_rating_test = train_test_split(
        X_rating,
        y_rating,
        test_size=0.10,
        random_state=seed
    )

    print(f"Test reviews: {len(X_rating_test)}")

    # --------------------------------------------------
    # 1. TF-IDF + SVR
    # --------------------------------------------------

    print("Evaluating TF-IDF + SVR...", flush=True)

    baseline_predictions = baseline_model.predict(
        X_rating_test
    )

    all_results.append(
        {
            "Seed": seed,
            **evaluate_model(
                "TF-IDF + SVR",
                baseline_predictions,
                y_rating_test
            )
        }
    )

    # --------------------------------------------------
    # 2. Naive Bayes + Linear Regression
    # --------------------------------------------------

    print("Evaluating Naive Bayes + Linear Regression...", flush=True)

    positive_index = list(
        nb_sentiment_model.classes_
    ).index("positive")

    nb_features = nb_sentiment_model.predict_proba(
        X_rating_test
    )[:, positive_index]

    nb_predictions = nb_rating_model.predict(
        pd.DataFrame({
            "positive_probability": nb_features
        })
    )

    all_results.append(
        {
            "Seed": seed,
            **evaluate_model(
                "Naive Bayes + Linear Regression",
                nb_predictions,
                y_rating_test
            )
        }
    )

    # --------------------------------------------------
    # 3. VADER + Linear Regression
    # --------------------------------------------------

    print("Evaluating VADER + Linear Regression...", flush=True)

    vader_features = [
        vader_sentiment_model.polarity_scores(review)["compound"]
        for review in X_rating_test
    ]

    vader_predictions = vader_rating_model.predict(
        pd.DataFrame({
            "compound_score": vader_features
        })
    )

    all_results.append(
        {
            "Seed": seed,
            **evaluate_model(
                "VADER + Linear Regression",
                vader_predictions,
                y_rating_test
            )
        }
    )


# --------------------------------------------------
# Calculate mean and standard deviation
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

metric_columns = [
    "Accuracy",
    "Within 1 Accuracy",
    "Within 2 Accuracy",
    "MAE",
    "MSE",
    "Pearson"
]

summary = results_df.groupby("Model")[metric_columns].agg(
    ["mean", "std"]
)



# --------------------------------------------------
# Format and display results
# --------------------------------------------------

print("\n========== THREE MODEL COMPARISON ==========")
print(f"Number of experiments: {len(RANDOM_SEEDS)}")
print("Random seeds:", RANDOM_SEEDS)

# Table headers
headers = [
    "Model",
    "Accuracy",
    "Within 1",
    "Within 2",
    "MAE",
    "MSE",
    "Pearson"
]

# Format each row
display_rows = []

for model_name in summary.index:

    row = [model_name]

    for metric in metric_columns:

        mean_value = summary.loc[model_name, (metric, "mean")]
        std_value = summary.loc[model_name, (metric, "std")]

        if "Accuracy" in metric:
            mean_value *= 100
            std_value *= 100
            row.append(f"{mean_value:.2f}% ± {std_value:.2f}%")
        else:
            row.append(f"{mean_value:.4f} ± {std_value:.4f}")

    display_rows.append(row)


# Calculate column widths
column_widths = []

for i, header in enumerate(headers):
    max_width = max(
        len(header),
        max(len(row[i]) for row in display_rows)
    )
    column_widths.append(max_width)


# Print table header
header_line = " | ".join(
    headers[i].ljust(column_widths[i])
    for i in range(len(headers))
)

separator_line = "-+-".join(
    "-" * width for width in column_widths
)

print("\nMean ± Standard Deviation:\n")
print(header_line)
print(separator_line)

# Print table rows
for row in display_rows:
    print(
        " | ".join(
            row[i].ljust(column_widths[i])
            for i in range(len(headers))
        )
    )


# --------------------------------------------------
# Save results
# --------------------------------------------------

# Save formatted summary table
display_df = pd.DataFrame(display_rows, columns=headers)

display_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# Save individual experiment results
results_df.to_csv(
    ROOT_DIR / "three_model_individual_results.csv",
    index=False
)

print(f"\nSummary saved to: {OUTPUT_FILE}")
print(f"Individual results saved to: {ROOT_DIR / 'three_model_individual_results.csv'}")
