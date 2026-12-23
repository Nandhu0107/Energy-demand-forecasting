import os
import time
import warnings
import numpy as np
import pandas as pd
from pmdarima import auto_arima
from data_preprocess import load_daily, split, report

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

train, test = split(load_daily())

start = time.time()
model = auto_arima(train["value"], seasonal=False, stepwise=True, suppress_warnings=True)
print(model.summary())
pred = np.asarray(model.predict(n_periods=len(test)))
train_time = time.time() - start

report("arima", test["value"], pred)
print(f"training time: {train_time:.1f} s")

pd.DataFrame({"pred": pred}, index=test.index).to_csv("results/arima_pred.csv")
pd.DataFrame([{"model": "arima", "time_s": train_time}]).to_csv("results/arima_metrics.csv", index=False)
