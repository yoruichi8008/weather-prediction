# =====================================
# WEATHER DATA ANALYSIS & PREDICTION
# =====================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings("ignore")

# -------------------------------------
# 1. LOAD DATA
# -------------------------------------

try:
    df = pd.read_csv("weather.csv")
except:
    print("ERROR: weather.csv not found in this folder.")
    exit()

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Remove invalid rows
df = df.dropna()

# Sort by date
df = df.sort_values('Date')

# Set index
df.set_index('Date', inplace=True)

# Ensure daily frequency
df = df.asfreq('D')

# Fill missing temperature values
df['Temperature'] = df['Temperature'].interpolate()

print("\nDataset Loaded Successfully")
print(df.head())

# -------------------------------------
# 2. VISUALIZE DATA
# -------------------------------------

plt.figure()
plt.plot(df.index, df['Temperature'])
plt.title("Historical Temperature")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.show()

# -------------------------------------
# 3. ROLLING MEAN
# -------------------------------------

df['Rolling_Mean'] = df['Temperature'].rolling(window=5).mean()

plt.figure()
plt.plot(df['Temperature'], label="Original")
plt.plot(df['Rolling_Mean'], label="5-Day Rolling Mean")
plt.legend()
plt.title("Temperature Trend")
plt.show()

# -------------------------------------
# 4. LINEAR REGRESSION MODEL
# -------------------------------------

df_reset = df.reset_index()
df_reset['Date_Ordinal'] = df_reset['Date'].map(pd.Timestamp.toordinal)

X = df_reset[['Date_Ordinal']]
y = df_reset['Temperature']

model = LinearRegression()
model.fit(X, y)

df_reset['Predicted'] = model.predict(X)

plt.figure()
plt.plot(df_reset['Date'], y, label="Actual")
plt.plot(df_reset['Date'], df_reset['Predicted'], label="Linear Regression")
plt.legend()
plt.title("Linear Regression Prediction")
plt.show()

# -------------------------------------
# 5. MODEL EVALUATION
# -------------------------------------

mae = mean_absolute_error(y, df_reset['Predicted'])
mse = mean_squared_error(y, df_reset['Predicted'])

print("\nModel Evaluation")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))

# -------------------------------------
# 6. FUTURE PREDICTION (30 DAYS)
# -------------------------------------

future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=30)
future_ordinal = future_dates.map(pd.Timestamp.toordinal)

future_predictions = model.predict(future_ordinal.values.reshape(-1,1))

future_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Temperature": future_predictions
})

print("\nFuture 30-Day Forecast (Linear Regression)")
print(future_df)

plt.figure()
plt.plot(df.index, df['Temperature'], label="Historical")
plt.plot(future_dates, future_predictions, label="Future Forecast")
plt.legend()
plt.title("Future Temperature Prediction")
plt.show()

# -------------------------------------
# 7. ARIMA MODEL
# -------------------------------------

print("\nRunning ARIMA Model...")

if len(df) > 20:   # Only run if enough data
    arima_model = ARIMA(df['Temperature'], order=(1,1,1))
    arima_fit = arima_model.fit()
    arima_forecast = arima_fit.forecast(steps=30)

    arima_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=30)

    plt.figure()
    plt.plot(df.index, df['Temperature'], label="Historical")
    plt.plot(arima_dates, arima_forecast, label="ARIMA Forecast")
    plt.legend()
    plt.title("ARIMA Forecast (Next 30 Days)")
    plt.show()

    print("\nARIMA Forecast Values:")
    print(arima_forecast)

else:
    print("Not enough data for ARIMA (need at least 20 rows).")

print("\nProject Completed Successfully.")