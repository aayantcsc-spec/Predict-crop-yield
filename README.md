# Climate-Aware Crop Yield Predictor

A Streamlit demo that predicts crop yield (t/ha) for Indian states from crop records and daily weather indices.
It is a state-level research demo, not advice for individual farms.

![Animated illustration of crop growth and a changing yield estimate](app/assets/crop-yield-animation.gif)

## Setup on Windows

You need Python 3.12 from python.org. Keep the `app` folder next to `data` and `src`, because it reads from both.
Open PowerShell in the `app` folder and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. Press Ctrl+C in PowerShell to stop it.
After the first setup, only the last command is needed.

## Other commands

```powershell
.venv\Scripts\python train_model.py        # retrain (optional, a trained model is included)
.venv\Scripts\python -m pytest tests       # run the tests
```

## Files

| File | Purpose |
|---|---|
| `data_utils.py` | Loads and cleans the data, builds the model inputs |
| `train_model.py` | Trains the model, tests it on 2017-2020, saves everything to `models/` |
| `predict.py` | Makes one prediction and explains it with SHAP |
| `streamlit_app.py` | The three pages: Predict, Dashboard, About |
| `models/` | Saved model, metadata with test results, error per crop |
| `tests/` | Tests for data loading, prediction and the pages |

## If something goes wrong

- **"Missing model files"**: run `train_model.py`.
- **"No such file" for `crop_yield.csv`**: check that `app` is inside the project folder, next to `data`.
- **Port already in use**: add `--server.port 8502` to the start command.
