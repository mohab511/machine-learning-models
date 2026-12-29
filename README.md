# Machine Learning Models (Python & scikit-learn)

End-to-end supervised machine learning pipelines built in Python with **NumPy**, **Pandas**, **Matplotlib**, **Seaborn**, and **scikit-learn**, covering exploratory data analysis (EDA), data cleaning, feature scaling (`StandardScaler`), model training, and quantitative evaluation.

## Notebooks

### 1. Car Sales & Price Estimation — Linear Regression (`car_sales_linear_regression.ipynb`)
- **Goal:** Estimate car sales value from vehicle attributes including price/mileage and engineered features.
- **Pipeline:** Exploratory data analysis, outlier/missing-value handling, train/test split (`80/20`, `random_state=42`), feature standardization (`StandardScaler`), and `LinearRegression` modeling.
- **Results:** Test **$R^2 = 0.88$** (`0.8788`).

### 2. Airline Passenger Satisfaction — Logistic Regression (`airline_satisfaction_logistic_regression.ipynb`)
- **Goal:** Predict airline customer satisfaction across **8,440 passenger records** (18 features).
- **Pipeline:** Data inspection, categorical encoding and preprocessing, stratified/train-test split (`80/20`), `StandardScaler`, `LogisticRegression` classification, and confusion-matrix evaluation (`ConfusionMatrixDisplay`).
- **Results:** Test **Accuracy = 84%** (`83.95%`).

## Tech Stack

- Python 3
- NumPy & Pandas
- Matplotlib & Seaborn
- scikit-learn
- Jupyter Notebook

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```
