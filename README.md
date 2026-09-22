# Bye or Stay: Predicting Customer Goodbye in Telecom with ML

A Flask web app that predicts telecom customer churn using Support Vector Machine and Random Forest classifiers, based on the BigML Telecom Churn dataset.

## Features
- Upload and preview customer CSV data
- Correlation heatmap of usage features
- Train an SVM or Random Forest model on demand and see live accuracy
- Predict churn risk for a single customer from form input

## Results
- SVM accuracy: ~85.8%
- Random Forest accuracy: ~92.5%

## Tech stack
Python, Flask, Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000

## Project structure
```
app.py                  Flask app (routes, model training, prediction)
Dataset/                Telecom churn dataset (BigML)
Models/                 Saved trained models (.pkl)
templates/               HTML pages
```

## Dataset
Public BigML Telecom Churn dataset — customer usage, billing and service features with a churn label.

## Author
Sanjana C M
