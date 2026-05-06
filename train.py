
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from prophet import Prophet
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from preprocess import load_data
from preprocess import create_features

df = load_data()
df = create_features(df)
state = "California"
state_df = df[df["State"] == state]
train = state_df[:-56]
valid = state_df[-56:]
y_train = train["Total"]
y_valid = valid["Total"]
results = {}

sarima = SARIMAX(
    y_train,
    order=(1,1,1),
    seasonal_order=(1,1,1,7)
)
sarima_fit = sarima.fit(disp=False)
sarima_pred = sarima_fit.forecast(56)
sarima_rmse = np.sqrt(
    mean_squared_error(y_valid, sarima_pred)
)
results["SARIMA"] = (
    sarima_rmse,
    sarima_fit
)
print("SARIMA RMSE:", sarima_rmse)
prophet_train = train[["Date", "Total"]]
prophet_train.columns = ["ds", "y"]
prophet_model = Prophet()
prophet_model.fit(prophet_train)
future = prophet_model.make_future_dataframe(
    periods=56
)
forecast = prophet_model.predict(future)
prophet_pred = forecast["yhat"].tail(56).values
prophet_rmse = np.sqrt(
    mean_squared_error(y_valid, prophet_pred)
)
results["Prophet"] = (
    prophet_rmse,
    prophet_model
)
print("Prophet RMSE:", prophet_rmse)
features = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "day_of_week",
    "month"
]
X_train = train[features]
X_valid = valid[features]
xgb = XGBRegressor()
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_valid)
xgb_rmse = np.sqrt(
    mean_squared_error(y_valid, xgb_pred)
)
results["XGBoost"] = (
    xgb_rmse,
    xgb
)
print("XGBoost RMSE:", xgb_rmse)
scaler = MinMaxScaler()
scaled = scaler.fit_transform(
    state_df[["Total"]]
)
X = []
y = []
sequence_length = 30
for i in range(sequence_length, len(scaled)):
    X.append(scaled[i-sequence_length:i])
    y.append(scaled[i])
X = np.array(X)
y = np.array(y)
split_index = len(X) - 56
X_train_lstm = X[:split_index]
X_valid_lstm = X[split_index:]
y_train_lstm = y[:split_index]
y_valid_lstm = y[split_index:]

lstm = Sequential()
lstm.add(
    LSTM(64, input_shape=(sequence_length, 1))
)
lstm.add(Dense(1))
lstm.compile(
    optimizer="adam",
    loss="mse"
)
lstm.fit(
    X_train_lstm,
    y_train_lstm,
    epochs=5,
    batch_size=16,
    verbose=0
)
pred = lstm.predict(X_valid_lstm)
pred = scaler.inverse_transform(pred)
actual = scaler.inverse_transform(
    y_valid_lstm
)
lstm_rmse = np.sqrt(
    mean_squared_error(actual, pred)
)
results["LSTM"] = (
    lstm_rmse,
    lstm
)
print("LSTM RMSE:", lstm_rmse)
best_name = min(
    results,
    key=lambda x: results[x][0]
)
best_model = results[best_name][1]
joblib.dump(
    {
        "model_name": best_name,
        "model": best_model
    },
    "models/best_model.pkl"
)
print("Best Model:", best_name)