# Stroke Prediction using Machine Learning

## Author

Radina Bakalov

---

A beginner-friendly end-to-end machine learning project predicting stroke risk from patient health data.

## Overview

Using the [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) from Kaggle, 
this notebook walks through a complete ML pipeline including data exploration, preprocessing, modeling, and evaluation.

## Key Challenge

The dataset is heavily imbalanced, with only ~6% of patients having strokes. 
Most models defaulted to predicting "no stroke" for everyone, achieving high accuracy while being completely useless. 
The real work was handling this imbalance properly.

## Results

Best model: **Logistic Regression with `class_weight="balanced"`**, catching 77% of actual stroke cases compared to 0% with the baseline.

## Pipeline

1. Data exploration and visualization
2. Preprocessing: missing value imputation, label encoding, dropping irrelevant features
3. Baseline modeling with 5 classifiers
4. Handling class imbalance with `class_weight="balanced"`
5. Hyperparameter tuning with `RandomizedSearchCV`

## Libraries

pandas, NumPy, Matplotlib, seaborn, scikit-learn
