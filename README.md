# 🏠 USA House Price Prediction using Machine Learning

This project predicts house prices in the USA using various machine learning regression algorithms. The model is trained on housing features such as average area income, house age, number of rooms, bedrooms, and population to estimate the selling price of a house.

## 📌 Project Overview

The objective of this project is to build and compare multiple regression models for predicting house prices. The dataset is preprocessed, unnecessary features are removed, models are trained, and their performances are evaluated using standard regression metrics.

## 🚀 Features

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Feature selection
- Train-Test Split
- Multiple Regression Algorithms
- Model Performance Comparison
- House Price Prediction

## 📂 Dataset

**Dataset:** USA Housing Dataset

### Features

- Avg. Area Income
- Avg. Area House Age
- Avg. Area Number of Rooms
- Avg. Area Number of Bedrooms
- Area Population

### Target

- Price

### Ignored Feature

- Address (Text column)

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- XGBoost
- CatBoost
- Jupyter Notebook

## 🤖 Machine Learning Models

The following regression models are implemented:

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- SGD Regressor
- Huber Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)
- K-Nearest Neighbors Regressor
- Polynomial Regression
- Multi-Layer Perceptron (MLP) Regressor
- LightGBM Regressor
- XGBoost Regressor
- CatBoost Regressor

## 📈 Evaluation Metrics

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

The best-performing model is selected based on these metrics.

## 📁 Project Structure

```
House-Price-Prediction/
│── USA_Housing.csv
│── House_Price_Prediction.ipynb
│── requirements.txt
│── README.md
```

## 🎯 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Model deployment using Flask or Streamlit
- Feature importance visualization
- Interactive web application
