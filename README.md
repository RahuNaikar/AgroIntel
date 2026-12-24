# 🌿 AgroIntel

[![Tests](https://github.com/RahuNaikar/AgroIntel/actions/workflows/tests.yml/badge.svg)](https://github.com/RahuNaikar/AgroIntel/actions/workflows/tests.yml)

A farm planning app for Indian crops. It suggests crops, estimates yield, turns a soil test into a fertilizer
shopping list and plans the week's watering from a live weather forecast.

**[Open the live app](https://agrointel-slf8ewo8npzk2vs5wf3tmx.streamlit.app/)** (it may take a minute to wake up)

Built with Python, Streamlit, scikit-learn, Plotly and Flask.

## What it does

| Page | What you get | How it works |
|---|---|---|
| Farm plan | Fertilizer, watering and weather alerts for one field, as a download | Combines the tools below |
| Crop recommendation | 23 crops ranked for your soil and climate, with the reasons | Random forest |
| Yield prediction | Tonnes per hectare with a likely range | Gradient boosting |
| Fertilizer advisor | Kilograms and bags of urea, DAP, SSP and MOP | Soil-test ratings and general crop doses |
| Weather forecast | Seven days for any place in India, with farm alerts | Live data from Open-Meteo |
| Irrigation advisor | Which days to water, and how much | FAO-56 daily soil-water balance |
| Leaf health check | Share of yellow, brown, orange and white areas on a leaf | Image processing |
| Market prices | Price trends and monthly averages | Sample data or your own CSV |
| Analytics and models | Crop comparison and model test results | – |

## Data and limits

- **The crop and yield models are trained on simulated data.** The data is generated from general crop ranges in
  [`utils/crops.py`](utils/crops.py). The scores below show how well the models learned that simulation, not how they would do on real farms.
- **The leaf check is not a disease model.** It measures colours and lists possible causes.
- **The sample market prices are simulated.** Upload a CSV to use real ones.
- **Fertilizer doses and crop water values are general figures.** Confirm them with a Soil Health Card or the local agriculture office.

| Model | Result on held-back simulated data | Simple baseline |
|---|---|---|
| Crop recommendation | 89.6% accuracy, 99.6% in the top three, 85.4% in 5-fold validation | 4.3% (random guess) |
| Yield prediction | R² 0.97, average error 2.8% of the crop's maximum yield | 21.6% (always guess the average) |

## Run it

Needs Python 3.11 or 3.12.

```bash
git clone https://github.com/RahuNaikar/AgroIntel.git
cd AgroIntel
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models are included. To rebuild the data and models, run `python models/train_models.py`.
If the installed scikit-learn does not match the saved models, the app retrains them by itself.

## API

```bash
pip install -r requirements-dev.txt
python backend/flask_api.py     # http://127.0.0.1:5000
```

| Method | Path | Fields |
|---|---|---|
| GET | `/health` | – |
| POST | `/predict/crop` | `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` |
| POST | `/predict/yield` | `crop`, `rainfall_mm`, `temperature`, `fertilizer_kg`, optional `area_ha` |
| POST | `/plan/fertilizer` | `crop`, `nitrogen`, `phosphorus`, `potassium`, optional `ph`, `area_ha` |
| POST | `/plan/irrigation` | `crop`, `stage`, `soil`, `moisture`, `et0` (list), `rain` (list), optional `area_ha`, `method` |

A missing or impossible value returns status 400 with a message that says what to fix.

## Tests

```bash
pytest
ruff check .
```

The tests cover the calculations, both models, every page and option, weather outages, bad uploads and the API.
GitHub runs them on every push.

## Project layout

```
app.py              navigation and page setup
views/              one file per page
utils/predictor.py  crop, yield, fertilizer and irrigation calculations
utils/training.py   simulated data and model training
utils/              crops, weather, leaf_analysis, market, report, ui
backend/            Flask API that uses the same calculations
models/             training script, saved models and test results
tests/              automated tests
```
