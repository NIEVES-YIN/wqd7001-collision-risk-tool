# Collision Severity Risk Tool (WQD7001 GA2, Group 14)

A Streamlit app that places a described road collision in one of ten risk groups and explains the result,
using the group's best model (XGBoost, PR-AUC 0.431) trained on Great Britain's 2025 STATS19 data.

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit page |
| `risk_model.py` | Loads the model, one-hot encodes the input, computes the risk group and SHAP explanation |
| `tree_engine.py` | Reads the XGBoost trees from JSON and computes predictions and exact TreeSHAP in pure Python, so no xgboost package or libomp is needed |
| `xgb_model.json` | The trained XGBoost model in plain XGBoost JSON, saved by `GA2_STATS19_modelling.ipynb` (Section 6b) |
| `app_meta.json` | Model column order, feature lists, default values, risk-group cut-offs and test metrics, saved by the same notebook |
| `requirements.txt` | Packages: streamlit, altair, pandas, numpy (no scikit-learn or xgboost needed, so any recent Python works on Mac, Windows or Linux) |

## Run on your own computer
```
pip install -r requirements.txt
streamlit run app.py
```
The page opens at http://localhost:8501 and works without internet.

## Put it online (Streamlit Community Cloud, free)
1. Create a public GitHub repository and upload the six files above.
2. Sign in at https://share.streamlit.io with GitHub, choose **Create app**, pick the repository, branch `main`, file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 (any recent version works), then **Deploy**.
Free apps sleep after a few days without visits; the first visit then takes about a minute to wake up.

## Rebuild the model
Run `GA2_STATS19_modelling.ipynb` from the top. Section 6b rewrites `xgb_model.joblib` and `app_meta.json`.
