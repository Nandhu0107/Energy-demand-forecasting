import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error

test_days = 730


def load_daily():
    df = pd.read_csv("PJME_hourly.csv")
    df.columns = df.columns.str.lower()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index().rename(columns={"pjme_mw": "value"})
    df = df[~df.index.duplicated(keep="first")]
    df = df.asfreq("h").interpolate()
    return df["value"].resample("D").mean().to_frame("value")


def split(daily):
    return daily.iloc[:-test_days], daily.iloc[-test_days:]


def report(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name}: mae={mae:.2f}  rmse={rmse:.2f}")
    return mae, rmse


def eda(daily):
    train, test = split(daily)
    print(daily.describe())
    print("missing:", daily["value"].isna().sum())
    print("range:", daily.index.min().date(), "to", daily.index.max().date())
    print("rows:", len(daily), "| train:", len(train), "| test:", len(test))
    print("adf p-value:", round(adfuller(daily["value"], result_object=False)[1], 4))


if __name__ == "__main__":
    daily = load_daily()
    eda(daily)
    daily.to_csv("clean_daily.csv")
