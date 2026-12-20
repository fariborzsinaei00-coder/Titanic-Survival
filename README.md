# Titanic Survival Prediction

## Project Overview
This project uses Machine Learning to predict whether a passenger would survive the Titanic disaster based on passenger information.

The project follows a complete Machine Learning workflow, including data exploration, preprocessing, feature engineering, model training, evaluation, hyperparameter tuning, and model saving.

## Dataset
- Source: Kaggle Titanic Dataset
- Training samples: 891
- Features: 11 input features after feature engineering
- Target: `Survived`

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Models
Three classification models were trained and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Cross-validation and GridSearchCV were used to compare models and tune hyperparameters.

## Feature Engineering
The following features were created:
- `FamilySize`
- `IsAlone`
- `HasCabin`
- `Title`

## Final Model
The selected model is a Logistic Regression pipeline.

| Metric | Result |
|---|---:|
| Test Accuracy | 83.24% |
| Precision (Survived) | 0.80 |
| Recall (Survived) | 0.75 |
| F1-score (Survived) | 0.78 |

## Model Saving and Loading
The final trained model was saved using Joblib:

`models/titanic_model.pkl`

The saved model was successfully loaded and tested without retraining.

## New Passenger Prediction
The model was also tested with a new passenger record that was not part of the original dataset.

Prediction:
**Not Survived**

## Project Structure
```text
Titanic-Survival/
├── data/
│   └── train.csv
├── models/
│   └── titanic_model.pkl
├── notebooks/
├── src/
│   └── inspect_data.py
├── README.md
└── requirements.txt
```

## How to Run
1. Clone or download this repository.
2. Install the required packages:

   `pip install -r requirements.txt`

3. Run the Python project:

   `python src/inspect_data.py`

## Conclusion
This project demonstrates an end-to-end Machine Learning classification workflow, from raw data exploration to model deployment preparation and prediction on new data.