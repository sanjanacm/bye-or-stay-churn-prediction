import base64
import hashlib
import io
import os
import re
from functools import lru_cache

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import Flask, redirect, render_template, request, url_for
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024

FEATURES = ['Call Failure', 'Complains', 'Subscription Length', 'Charge Amount', 'Seconds of Use',
            'Frequency of use', 'Frequency of SMS', 'Distinct Called Numbers', 'Age Group', 'Tariff Plan', 'Status']


def clean(df):
    df = df.rename(columns=lambda c: ' '.join(c.split()))
    missing = [c for c in FEATURES + ['Churn'] if c not in df.columns]
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(missing))
    df = df[FEATURES + ['Churn']].apply(pd.to_numeric, errors='coerce').dropna()
    return df.drop_duplicates().astype({'Churn': int})


def train_models(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df['Churn'], test_size=0.2, random_state=42, stratify=df['Churn'])
    candidates = {
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced')),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, random_state=42),
        'SVM': CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC()), ensemble=False),
    }
    models, scores = {}, []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        models[name] = model
        scores.append({
            'name': name,
            'accuracy': round(accuracy_score(y_test, pred) * 100, 1),
            'precision': round(precision_score(y_test, pred, zero_division=0) * 100, 1),
            'recall': round(recall_score(y_test, pred) * 100, 1),
            'f1': round(f1_score(y_test, pred) * 100, 1),
        })
    return models, sorted(scores, key=lambda s: s['f1'], reverse=True)


@lru_cache(maxsize=3)
def load_project(key):
    data = clean(pd.read_csv(os.path.join('uploads', key + '.csv')))
    models, scores = train_models(data)
    return data, models, scores


@lru_cache(maxsize=1)
def load_sample():
    data = clean(pd.read_csv(os.path.join('Dataset', 'customer_churn.csv')))
    models, scores = train_models(data)
    return data, models, scores


def history_path(key):
    return os.path.join('uploads', key + '_history.csv')


def get_project(key):
    if re.fullmatch('[0-9a-f]{12}', key) and os.path.exists(os.path.join('uploads', key + '.csv')):
        return load_project(key)
    return None


def rate(data, mask):
    return round(float(data.loc[mask, 'Churn'].mean()) * 100, 1) if mask.any() else 0


def chart_data(data, model):
    failures = data['Call Failure']
    months = data['Subscription Length']
    top = sorted(zip(FEATURES, model.feature_importances_), key=lambda p: p[1], reverse=True)[:6]
    return {
        'split': [int((data['Churn'] == 0).sum()), int((data['Churn'] == 1).sum())],
        'complaints': [rate(data, data['Complains'] == 0), rate(data, data['Complains'] == 1)],
        'status': [rate(data, data['Status'] == 1), rate(data, data['Status'] == 2)],
        'failures': [rate(data, failures == 0), rate(data, (failures > 0) & (failures <= 10)), rate(data, failures > 10)],
        'months': [rate(data, months < 24), rate(data, (months >= 24) & (months < 36)), rate(data, months >= 36)],
        'factors': [name for name, _ in top],
        'weights': [round(float(w) * 100, 1) for _, w in top],
    }


def retention_tips(v, leaving):
    if not leaving:
        return ['No discount needed. Send a thank-you message and keep service quality steady.']
    tips = []
    if v['Complains']:
        tips.append('Call back and solve the complaint first. It costs less than a discount.')
    if v['Call Failure'] > 10:
        tips.append('Check network coverage in their area and tell them what will be fixed.')
    if v['Status'] == 2:
        tips.append('Offer a small recharge bonus that applies only when they use the service again.')
    if v['Tariff Plan'] == 1:
        tips.append('Offer a contract plan with a modest discount, so revenue stays predictable.')
    return tips or ['Ask for feedback and offer a small loyalty reward linked to renewal.']


@app.route('/')
def home():
    data, models, _ = load_sample()
    return render_template('index.html', charts=chart_data(data, models['Random Forest']))


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'GET':
        return render_template('upload.html')
    files = [f for f in request.files.getlist('file') if f.filename.lower().endswith('.csv')]
    if not files:
        return render_template('upload.html', error='Choose a .csv file.')
    try:
        df = pd.concat([pd.read_csv(f.stream) for f in files], ignore_index=True)
        data = clean(df)
        if data['Churn'].nunique() < 2 or data['Churn'].value_counts().min() < 10:
            raise ValueError('The dataset needs at least 10 customers who left and 10 who stayed.')
    except ValueError as e:
        return render_template('upload.html', error=str(e))
    content = df.to_csv(index=False)
    key = hashlib.sha256(content.encode()).hexdigest()[:12]
    os.makedirs('uploads', exist_ok=True)
    with open(os.path.join('uploads', key + '.csv'), 'w') as out:
        out.write(content)
    return redirect(url_for('visualize', key=key))


@app.route('/visualize/<key>')
def visualize(key):
    project = get_project(key)
    if not project:
        return redirect(url_for('upload'))
    data, models, scores = project
    plt.figure(figsize=(11, 8))
    sns.heatmap(data[FEATURES + ['Churn']].corr(), annot=True, fmt='.2f', cmap='coolwarm')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return render_template('visualisations.html', key=key, total=len(data), rate=rate(data, data['Churn'] >= 0),
                           scores=scores, charts=chart_data(data, models['Random Forest']),
                           heatmap=base64.b64encode(buf.getvalue()).decode())


@app.route('/prediction/<key>', methods=['GET', 'POST'])
def prediction(key):
    project = get_project(key)
    if not project:
        return redirect(url_for('upload'))
    data, models, scores = project
    options = {n: [f'{v:g}' for v in sorted(data[n].unique())] for n in FEATURES}
    form = {n: options[n][len(options[n]) // 2] for n in FEATURES}
    error = None
    if request.method == 'POST':
        form = {n: request.form.get(n, '') for n in FEATURES}
        if all(form[n] in options[n] for n in FEATURES):
            values = {n: float(form[n]) for n in FEATURES}
            risk = float(models[scores[0]['name']].predict_proba(pd.DataFrame([values]))[0, 1])
            leaving = risk >= 0.5
            row = {'Result': 'Leave' if leaving else 'Stay', 'Churn risk %': round(risk * 100), **form}
            path = history_path(key)
            pd.DataFrame([row]).to_csv(path, mode='a', index=False, header=not os.path.exists(path))
            compare = ['Frequency of use', 'Frequency of SMS', 'Distinct Called Numbers']
            stayed = data.loc[data['Churn'] == 0, compare].mean().round(1).tolist()
            return render_template('result.html', key=key, risk=round(risk * 100), leaving=leaving,
                                   model=scores[0]['name'], tips=retention_tips(values, leaving),
                                   labels=compare, customer=[values[n] for n in compare], stayed=stayed)
        error = 'Choose a value from every list.'
    return render_template('predictions.html', key=key, fields=FEATURES, options=options, form=form, error=error)


@app.route('/history/<key>')
def history(key):
    if not get_project(key):
        return redirect(url_for('upload'))
    path = history_path(key)
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=['Result'])
    counts = [int((df['Result'] == 'Stay').sum()), int((df['Result'] == 'Leave').sum())]
    return render_template('history.html', key=key, columns=df.columns, rows=df.values.tolist()[::-1], counts=counts)


if __name__ == '__main__':
    app.run()
