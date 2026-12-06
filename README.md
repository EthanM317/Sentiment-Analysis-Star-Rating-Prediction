# Sentiment-Analysis-Star-Rating-Prediction
Final Project for CSCI 3052U


## Setup

- Clone repository:

`git clone https://github.com/EthanM317/Sentiment-Analysis-Star-Rating-Prediction.git`

- Download [IMDB movie reviews grouped by ratings](https://www.kaggle.com/datasets/mlopssss/imdb-movie-reviews-grouped-by-ratings?resource=download) and [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), place .csv files in project root


- Install the dependencies

`pip install -r requirements.txt`

- Combine IMDB movie reviews grouped by ratings .csv data files into one file:

`python initial-eda.py`

## Testing Models
- Generate main results table
  `python test_models.py`
## Retraining Models
- Retraining a model will automatically overwrite its existing .cache file
- Run appropriate command for the model you want to retrain:
- TF-IDF Baseline: `python baseline.py`
- VADER Baseline: `python VADER.py`
- Naive-Bayes + Linear Regression: `python model.py`
- Naive-Bayes + Polynomial Regression`python model-polynomial.py`
- Naive-Bayes + Random Forest Regressor `python model-randomForest.py`

