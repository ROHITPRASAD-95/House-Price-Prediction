# House Price Prediction

A Machine Learning project that predicts housing prices using regression techniques on the California Housing dataset. The project follows a 
complete end-to-end ML workflow, including data preprocessing, exploratory data analysis, model training, evaluation, and prediction.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

This project leverages the California Housing dataset to build a robust regression model capable of estimating house prices based on key housing 
attributes such as median income, house age, average rooms, population, and location.

The implementation is modular, scalable, and suitable for both learning and portfolio presentation.

---

## Features

- Complete machine learning pipeline
- Automated data preprocessing
- Exploratory Data Analysis (EDA)
- Model training using Random Forest Regressor
- Performance evaluation with multiple metrics
- Feature importance visualization
- Future price prediction support
- Google Colab compatible

---

## Project Structure

```text
House-Price-Prediction/
│
├── data/
│   └── housing.csv
├── notebooks/
│   └── House_Price_Prediction.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── models/
│   └── house_price_model.pkl
├── outputs/
│   ├── correlation_heatmap.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── model_results.csv
├── requirements.txt
├── main.py
└── README.md

Author

Rohit Kumar

GitHub: https://github.com/ROHITPRASAD-95
