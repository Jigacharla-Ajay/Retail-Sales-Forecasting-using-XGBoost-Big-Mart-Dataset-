## 📊 Big Mart Sales Prediction — Machine Learning Project

This project builds a regression model to predict sales for different retail outlets using the Big Mart Sales dataset.
It follows a complete end-to-end ML workflow: data cleaning, handling missing values, feature engineering, encoding, train–test split, model training using XGBoost, and evaluation using RMSE & R².

---

## 🚀 Project Highlights

Handles missing values intelligently
Fixes inconsistent categories
Removes outliers using percentile clipping
Feature engineering (log transforms, binning, outlet age
Encodes categorical variables
Trains a powerful XGBoost model
Evaluates using R² score and RMSE

---

## 🧬 Dataset

File: Train.csv
Target Column: Item_Outlet_Sales
Problem Type: Regression
Source: Big Mart Sales Dataset (Kaggle)

---

## Model Training (XGBoost)

model = XGBRegressor(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=7,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=1,
    reg_alpha=0.1,
    reg_lambda=1.2,
    random_state=42
)
---

## 🛠 Technologies Used

Python
NumPy
Pandas
Matplotlib
Seaborn
Scikit-Learn
XGBoost

## ⭐ Future Improvements

Hyperparameter tuning (RandomizedSearchCV / Optuna)
Try LightGBM / CatBoost
Model stacking
Web deployment using Flask / Streamlit
Feature importance visualization
