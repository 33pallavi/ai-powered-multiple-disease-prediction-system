# Multi-Disease Health Risk Predictor

This app provides a simple web interface for estimating risk for diabetes, heart disease, liver disease, and kidney failure using explainable scoring.

## Features
- Interactive form for age, BMI, blood pressure, glucose, cholesterol, smoking, alcohol use, and exercise
- Four disease risk outputs with label and probability
- SHAP-style explanation summary showing the strongest contributing features
- PDF health summary download
- Doctor appointment booking link

## Run locally
```bash
cd health_app
python app.py
```
Then open http://127.0.0.1:5000

## Test
```bash
python -m pytest -q
```
