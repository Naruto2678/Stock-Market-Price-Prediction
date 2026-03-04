import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv(r"D:\Stock-Market-Price-Prediction\portfolio_data.csv")
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)
df.set_index('Date', inplace=True)

# Choose stock dynamically
available_stocks = df.columns.tolist()
print("Available Stocks:", available_stocks)

target = input("Enter stock symbol (e.g., AMZN, NFLX, BTC): ").upper()

if target not in available_stocks:
    print("❌ Stock not found in dataset.")
    exit()

data = df[[target]].copy()
print(f"✅ Predicting for {target}")

# =====================================
# 2. REGRESSION MODEL
# =====================================

data['Prev_Day'] = data[target].shift(1)
data['MA_7'] = data[target].rolling(7).mean()
data['MA_30'] = data[target].rolling(30).mean()

data.dropna(inplace=True)

X = data[['Prev_Day', 'MA_7', 'MA_30']]
y = data[target]

train_size = int(len(data) * 0.8)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

reg_predictions = reg_model.predict(X_test)

r2_reg = r2_score(y_test, reg_predictions)

print("\n📊 REGRESSION R²:", round(r2_reg, 4))

# =====================================
# 3. LSTM MODEL
# =====================================

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data[[target]])

X_lstm = []
y_lstm = []

for i in range(60, len(scaled_data)):
    X_lstm.append(scaled_data[i-60:i, 0])
    y_lstm.append(scaled_data[i, 0])

X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)
X_lstm = X_lstm.reshape(X_lstm.shape[0], X_lstm.shape[1], 1)

split = int(0.8 * len(X_lstm))

X_train_lstm = X_lstm[:split]
X_test_lstm = X_lstm[split:]
y_train_lstm = y_lstm[:split]
y_test_lstm = y_lstm[split:]

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_lstm.shape[1],1)),
    LSTM(50),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_train_lstm, y_train_lstm, epochs=15, batch_size=32, verbose=0)

lstm_predictions = model.predict(X_test_lstm)
lstm_predictions = scaler.inverse_transform(lstm_predictions)
real_prices = scaler.inverse_transform(y_test_lstm.reshape(-1,1))

r2_lstm = r2_score(real_prices, lstm_predictions)

print("🤖 LSTM R²:", round(r2_lstm, 4))

# =====================================
# 4. 30-DAY FUTURE FORECAST 
# =====================================

last_60_days = scaled_data[-60:]
future_predictions = []

current_input = last_60_days.reshape(1, 60, 1)

for _ in range(30):
    next_pred = model.predict(current_input, verbose=0)
    
    future_predictions.append(next_pred[0, 0])
    
    # Correct reshaping
    next_pred_reshaped = next_pred.reshape(1, 1, 1)
    
    current_input = np.concatenate(
        (current_input[:, 1:, :], next_pred_reshaped),
        axis=1
    )

future_predictions = scaler.inverse_transform(
    np.array(future_predictions).reshape(-1, 1)
)

# =====================================
# 5. VISUALIZATION
# =====================================

plt.figure(figsize=(14,6))
plt.plot(y_test.index, y_test.values, label="Actual")
plt.plot(y_test.index, reg_predictions, label="Regression", linestyle='--')
plt.title(f"{target} - Regression Prediction")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(14,6))
plt.plot(real_prices, label="Actual")
plt.plot(lstm_predictions, label="LSTM")
plt.title(f"{target} - LSTM Prediction")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12,5))
plt.plot(future_predictions, label="Next 30 Days Forecast")
plt.title(f"{target} - 30 Day Future Forecast (LSTM)")
plt.legend()
plt.grid(True)
plt.show()

print("\n✅ Advanced Project Completed Successfully!")