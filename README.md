# Beijing Air Quality Forecasting

A deep learning project that uses LSTM neural networks to predict **PM2.5** air pollution levels in Beijing using historical weather and pollution data.

## Project Overview

Air pollution is a major environmental and public health problem in many cities. **PM2.5** particles are especially harmful because they can penetrate deep into the lungs and contribute to serious health issues. This project builds a time series forecasting model to predict future PM2.5 levels so that governments and communities can act earlier.

## Dataset

Hourly air quality and weather measurements from Beijing, including:

- **PM2.5 concentration** (target)
- **Temperature (TEMP)**
- **Dew Point (DEWP)**
- **Pressure (PRES)**
- **Wind Speed (Iws)**
- **Snow (Is)** and **Rain (Ir)**
- **Wind direction** (one-hot encoded, e.g., NW/SE/CV)
- **Datetime** (hourly timestamps)

**Source:** Kaggle Beijing Air Quality competition dataset.

> Note: This repository includes `train.csv` and `test.csv` under `data/` for convenience in local runs.

## Project Structure

```text
air-quality-forecasting/
├── notebooks/
│   └── Air_Quality_Forecasting_Final.ipynb  # Complete solution (end-to-end)
├── data/
│   ├── train.csv
│   └── test.csv
├── submissions/                              # Kaggle submission files (generated)
├── requirements.txt                          # Python dependencies
└── README.md
```

## Methods Used

### Data Preprocessing

- Missing-value handling for PM2.5 (forward fill / backward fill / interpolation as needed)
- Cyclical encoding for time features (hour, month) using sine/cosine transforms
- Feature engineering:
  - Lag features (up to 24 hours)
  - Rolling statistics (mean/std/min/max)
  - Interaction features (e.g., temperature–dew point spread)
- Feature scaling using `StandardScaler`
- **24-hour lookback window** for supervised sequence creation

### Model Architecture

- **LSTM (Long Short-Term Memory)** stacked architecture (e.g., two layers such as 100 and 50 units)
- Regularization: Dropout, optional L2 regularization, Batch Normalization (as used in notebook)
- Optimizer: Adam (typical LR = 0.001)
- Loss: MAE (training), with RMSE used for evaluation/competition scoring

### Training Techniques

- Early stopping (patience ~10) to prevent overfitting
- Learning rate reduction on plateau
- Model checkpointing to save best model
- Temporal train/validation split (no shuffling)

## Experiments (Summary)

The notebook includes systematic hyperparameter search (broad → refined) over common settings such as:

- LSTM layers/units
- Sequence length (12/24/48 hours)
- Dropout rate (0.1–0.4)
- Learning rate (0.01/0.001/0.0001)
- Batch size (24/32/64/128)

> Final results and exact configurations are documented in the notebook outputs.

## Requirements

Install dependencies from:

```bash
pip install -r requirements.txt
```

(Recommended: Python 3.8+)

## How to Reproduce Results

1. **Clone this repository**
   ```bash
   git clone https://github.com/michaelmusembi/air-quality-forecasting.git
   cd air-quality-forecasting
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook**
   - Open: `notebooks/Air_Quality_Forecasting_Final.ipynb`
   - Run all cells top-to-bottom (the notebook is structured sequentially)
   - Ensure file paths point to `./data/train.csv` and `./data/test.csv`

4. **Generate submission**
   - Save Kaggle-ready predictions into `submissions/` (filename depends on notebook settings)

## Key Findings (High Level)

- **Temporal context matters:** a 24-hour window captures daily cycles and improves accuracy.
- **Feature engineering helps:** cyclical time encoding + lag/rolling features improve learning of periodicity and trends.
- **Regularization is important:** dropout + early stopping reduce overfitting and stabilize training.

## Future Improvements

- Try GRU/BiLSTM, attention mechanisms, or transformer-based time series models
- Add external signals (traffic/industry/holidays, neighboring stations)
- Use Bayesian optimization or ensembling for stronger leaderboard performance
- Consider loss weighting to better capture extreme PM2.5 spikes

## License

Educational use.

## Author

**Michael Musa Musembi**  
Machine Learning Engineer  
GitHub: https://github.com/michaelmusembi
