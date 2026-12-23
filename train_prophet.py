import os
import time
import warnings
import pandas as pd
from prophet import Prophet
from data_preprocess import load_daily, split, report

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

train, test = split(load_daily())
p_df = train.reset_index().rename(columns={"datetime": "ds", "value": "y"})

start = time.time()
m = Prophet(yearly_seasonality=True, weekly_seasonality=True)
m.add_country_holidays(country_name="US")
m.fit(p_df)
forecast = m.predict(m.make_future_dataframe(periods=len(test)))
pred = forecast["yhat"].iloc[-len(test):].values
train_time = time.time() - start

report("prophet", test["value"], pred)
print(f"training time: {train_time:.1f} s")

pd.DataFrame({"pred": pred}, index=test.index).to_csv("results/prophet_pred.csv")
pd.DataFrame([{"model": "prophet", "time_s": train_time}]).to_csv("results/prophet_metrics.csv", index=False)
