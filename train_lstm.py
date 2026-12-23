import os
import time
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from data_preprocess import load_daily, split, report

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
np.random.seed(42)
tf.random.set_seed(42)

window = 30
train, test = split(load_daily())

scaler = MinMaxScaler()
train_s = scaler.fit_transform(train[["value"]])
test_s = scaler.transform(test[["value"]])


def make_windows(arr, n=window):
    x = np.array([arr[i - n:i, 0] for i in range(n, len(arr))])
    y = np.array([arr[i, 0] for i in range(n, len(arr))])
    return x[..., None], y


x_train, y_train = make_windows(train_s)
x_test, _ = make_windows(np.vstack([train_s[-window:], test_s]))

model = Sequential([Input(shape=(window, 1)), LSTM(64), Dropout(0.2), Dense(1)])
model.compile(optimizer="adam", loss="mse")

start = time.time()
model.fit(x_train, y_train, epochs=50, batch_size=32, validation_split=0.1,
          callbacks=[EarlyStopping(patience=5, restore_best_weights=True)], verbose=1)
train_time = time.time() - start

pred = scaler.inverse_transform(model.predict(x_test)).ravel()

report("lstm (one-step-ahead)", test["value"], pred)
print(f"training time: {train_time:.1f} s")

pd.DataFrame({"pred": pred}, index=test.index).to_csv("results/lstm_pred.csv")
pd.DataFrame([{"model": "lstm", "time_s": train_time}]).to_csv("results/lstm_metrics.csv", index=False)
