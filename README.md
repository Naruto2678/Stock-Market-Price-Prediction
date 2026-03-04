#  Stock Market Price Prediction

This project implements Machine Learning and Deep Learning models to forecast stock prices using historical time-series data.

---

##  Project Overview

The system predicts stock prices using:

-  Linear Regression (Machine Learning)
-  LSTM (Long Short-Term Memory Neural Network)
-  30-Day Future Forecasting
-  Time-Series Feature Engineering
-  Data Visualization using Matplotlib

---

##  Models Implemented

### 1️ Linear Regression
- Used lag-based features (Previous Day Price)
- Added Moving Averages (MA-7, MA-30)
- Achieved **R² Score ≈ 0.88**

### 2 LSTM Neural Network
- Scaled data using MinMaxScaler
- Created 60-day time windows
- Predicted next-day prices
- Implemented 30-day future forecasting

---

## Features

- Chronological Train-Test Split (80-20)
- Moving Average Feature Engineering
- Data Scaling for LSTM
- Model Performance Evaluation using R² Score
- Prediction Visualization using Matplotlib

---

## Project Structure
