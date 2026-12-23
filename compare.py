import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from data_preprocess import load_daily, split

os.makedirs("results", exist_ok=True)
daily = load_daily()
test = split(daily)[1]
y = test["value"].values

preds = {"naive": daily["value"].shift(7).loc[test.index].values}
times = {"naive": 0.0}
for n in ["arima", "prophet", "lstm"]:
    preds[n] = pd.read_csv(f"results/{n}_pred.csv")["pred"].values
    times[n] = pd.read_csv(f"results/{n}_metrics.csv")["time_s"].iloc[-1]

table = pd.DataFrame({
    "model": list(preds),
    "mae": [mean_absolute_error(y, p) for p in preds.values()],
    "rmse": [np.sqrt(mean_squared_error(y, p)) for p in preds.values()],
    "mape_%": [np.mean(np.abs((y - p) / y)) * 100 for p in preds.values()],
    "train_time_s": [times[n] for n in preds],
}).sort_values("mae").round(2)

print(table.to_string(index=False))
table.to_csv("results/comparison_table.csv", index=False)
pd.DataFrame({"actual": y, **preds}, index=test.index).to_csv("results/all_predictions.csv")

plt.figure(figsize=(14, 6))
plt.plot(test.index, y, label="actual", color="black")
for n, p in preds.items():
    if n != "naive":
        plt.plot(test.index, p, label=n, alpha=0.8)
plt.title("actual vs predicted")
plt.legend()
plt.tight_layout()
plt.savefig("results/compare_line.png")

table.set_index("model")[["mae", "rmse"]].plot(kind="bar", figsize=(8, 5), rot=0)
plt.title("error comparison (lower is better)")
plt.tight_layout()
plt.savefig("results/compare_bar.png")
plt.show()
