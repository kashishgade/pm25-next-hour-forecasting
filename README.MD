# PM2.5 Next-Hour Forecasting

## Overview
This project focuses on forecasting next-hour PM2.5 concentration using historical air quality data from Beijing (2010–2014).

The objective was to compare classical machine learning and deep learning approaches for short-term air pollution prediction.

## Models Implemented
1. Linear Regression
2. Artificial Neural Network (MLP)
3. 1D Convolutional Neural Network (24-hour window)

## Feature Engineering
- Linear interpolation of missing PM2.5 values
- Lag features (1h, 3h, 6h, 12h, 24h)
- Moving averages (3-hour and 24-hour)
- Time-based features (hour, day-of-week, month)
- One-hot encoding of wind direction
- Proper time-series train-test split (2014 used as test set)

## Model Evaluation
Models were evaluated using:
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score

## Final Model Selection

Although deep learning models (ANN and 1D-CNN) showed competitive performance, **Linear Regression was selected as the final model** due to:

- Interpretability of coefficients  
- Lower computational complexity  
- Stability across time  
- Easier deployment in resource-constrained environments  

This highlights that classical statistical models can remain strong baselines in short-term environmental forecasting tasks.

## Dataset
Beijing PM2.5 Dataset (2010–2014)  
Available at: UCI Machine Learning Repository

## How to Run

### 1. Clone the repository
git clone https://github.com/your-username/your-repo-name.git

### 2. Navigate to project directory
cd your-repo-name

### 3. Create virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # Linux / Mac
# .venv\Scripts\activate    # Windows

### 4. Install dependencies
pip install -r requirements.txt

### 5. Run Streamlit app
streamlit run app.py
