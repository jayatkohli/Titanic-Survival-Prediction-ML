# Titanic Survival Prediction using Machine Learning

## Overview

This project predicts whether a passenger survived the Titanic disaster using machine learning techniques in Python. The workflow includes data preprocessing, feature encoding, hyperparameter tuning, model evaluation, and feature importance analysis.

The project was developed as part of my machine learning learning journey to gain hands-on experience with building end-to-end classification pipelines using Scikit-learn.

## Dataset

The project uses the Titanic dataset available through the Seaborn library.

Features used:

* Passenger Class (Pclass)
* Sex
* Age
* Number of Siblings/Spouses Aboard (SibSp)
* Number of Parents/Children Aboard (Parch)
* Fare
* Passenger Class Category
* Who (Man/Woman/Child)
* Adult Male
* Alone

Target Variable:

* Survived (0 = No, 1 = Yes)

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

## Machine Learning Workflow

### Data Preprocessing

* Missing numerical values handled using median imputation.
* Missing categorical values handled using most frequent value imputation.
* Numerical features standardized using StandardScaler.
* Categorical features encoded using OneHotEncoder.

### Model Training

A Random Forest Classifier was trained using a Scikit-learn Pipeline to ensure a streamlined and reproducible workflow.

### Hyperparameter Tuning

GridSearchCV was used with Stratified 5-Fold Cross Validation to optimize:

* Number of estimators
* Maximum tree depth
* Minimum samples required to split a node

### Evaluation

The model was evaluated using:

* Classification Report
* Confusion Matrix
* Test Accuracy
* Feature Importance Analysis

## Results

The model successfully classified passenger survival outcomes and identified the most influential features contributing to predictions.

Key observations:

* Passenger sex significantly influenced survival probability.
* Higher passenger class was associated with better survival chances.
* Fare and age also contributed to model predictions.

## Visualizations

The project includes:

1. Confusion Matrix Heatmap
2. Feature Importance Plot

## Project Structure

Titanic-Survival-Prediction/

├── titanic_survival_prediction.ipynb

├── titanic_survival_prediction.py

├── images/

│   ├── confusion_matrix.png

│   └── feature_importance.png

├── requirements.txt

└── README.md

## Future Improvements

* Compare multiple classification algorithms.
* Add ROC Curve and AUC analysis.
* Perform feature engineering.
* Deploy the model using Flask or Streamlit.
* Experiment with advanced ensemble methods.

