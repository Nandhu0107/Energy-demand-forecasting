# Energy Demand Forecasting

Compares ARIMA, Prophet, and LSTM forecasts of daily electricity demand in the PJM East region, using the final 730 days as the test set.

![Actual and predicted demand](results/compare_line.png)

## Results

| Model | MAE (MW) | RMSE (MW) | MAPE | Training time |
|---|---|---|---|---|
| LSTM | 1,705.50 | 2,213.37 | 5.45% | 28.1 s |
| Prophet | 2,486.94 | 3,379.26 | 7.66% | 2.6 s |
| Naive (value 7 days earlier) | 3,257.02 | 4,404.62 | 10.18% | - |
| ARIMA (non-seasonal) | 7,061.79 | 7,950.55 | 24.73% | 101.3 s |

**These scores are not a like-for-like ranking.** The LSTM predicts one day ahead from the actual previous 30 days, and the naive baseline uses the actual value from a week earlier. ARIMA and Prophet forecast all 730 days without seeing any test data, which is a harder task.

## Getting Started

```bash
git clone https://github.com/Nandhu0107/energy-demand-forecasting.git
cd energy-demand-forecasting
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
python data_preprocess.py
python train_arima.py
python train_prophet.py
python train_lstm.py
python compare.py
```

Before running, download `PJME_hourly.csv` from the Hourly Energy Consumption dataset on Kaggle and place it in the project folder.

## Future Improvements

- Evaluate every model over the same forecast horizon
- Add a seasonal ARIMA model
- Include weather data

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
