from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('Models', exist_ok=True)

DATASET_PATH = os.path.join('Dataset', 'churn-bigml-20.csv')

# columns dropped because they either leak the target (charge columns are
# a fixed multiple of the matching "minutes" column) or add no signal
# (State / Area code / Account length are not behavioural features)
DROP_COLS = ['State', 'Area code', 'Total day charge', 'Total eve charge',
             'Total night charge', 'Total intl charge', 'Account length']

FEATURE_ORDER = ['International plan', 'Voice mail plan', 'Number vmail messages',
                  'Total day minutes', 'Total day calls', 'Total eve minutes',
                  'Total eve calls', 'Total night minutes', 'Total night calls',
                  'Total intl minutes', 'Total intl calls', 'Customer service calls']


def load_and_clean(path):
    """Load a churn CSV and return a numeric, model-ready dataframe."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df['International plan'] = df['International plan'].map({'Yes': 1, 'No': 0})
    df['Voice mail plan'] = df['Voice mail plan'].map({'Yes': 1, 'No': 0})
    if df['Churn'].dtype == object or df['Churn'].dtype == bool:
        df['Churn'] = df['Churn'].astype(str).map({'True': 1, 'False': 0, 'true': 1, 'false': 0}).fillna(df['Churn'])
    df['Churn'] = df['Churn'].astype(int)
    return df


def get_train_test():
    """Same dataset the original project used (BigML telecom churn set).
    Split 80/20 here in code rather than from two separate pre-split files."""
    df = load_and_clean(DATASET_PATH)
    X = df[FEATURE_ORDER]
    y = df['Churn']
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            filetype = os.path.splitext(file.filename)[1]
            if filetype == '.csv':
                path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(path)
                df = pd.read_csv(path)
                return render_template('view.html', col_name=df.columns,
                                        row_val=list(df.head(50).values.tolist()))
            else:
                return render_template('upload.html', msg='invalid')
    return render_template('upload.html')


@app.route('/viz')
def viz():
    df = load_and_clean(DATASET_PATH)
    plt.figure(figsize=(11, 8))
    sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)
    heatmap_b64 = base64.b64encode(buf.read()).decode('utf-8')
    return render_template('visualisations.html', heatmap=heatmap_b64)


@app.route('/model', methods=['GET', 'POST'])
def model():
    if request.method == 'POST':
        model_choice = int(request.form['model'])
        X_train, X_test, y_train, y_test = get_train_test()

        if model_choice == 1:
            clf = SVC()
            name = 'Support Vector Machine'
            fname = 'Models/SVC.pkl'
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=42)
            name = 'Random Forest'
            fname = 'Models/RFC.pkl'

        clf.fit(X_train, y_train)
        pickle.dump(clf, open(fname, 'wb'))
        pred = clf.predict(X_test)
        score = accuracy_score(y_test, pred)
        return render_template('model.html', msg='success', score=round(score * 100, 2), name=name)
    return render_template('model.html')


@app.route('/prediction', methods=['GET', 'POST'])
def pred():
    if request.method == 'POST':
        try:
            intl_plan = 1 if request.form['f1'] == 'Yes' else 0
            vmail_plan = 1 if request.form['f2'] == 'Yes' else 0
            values = [intl_plan, vmail_plan] + [float(request.form[f'f{i}']) for i in range(3, 13)]

            fname = 'Models/RFC.pkl' if os.path.exists('Models/RFC.pkl') else 'Models/SVC.pkl'
            if not os.path.exists(fname):
                return render_template('predictions.html', error='Please train a model first.')

            pred_model = pickle.load(open(fname, 'rb'))
            input_df = pd.DataFrame([values], columns=FEATURE_ORDER)
            res = pred_model.predict(input_df)[0]
            result = 'The customer is likely to churn (leave).' if res == 1 else 'The customer is likely to stay.'
            return render_template('predictions.html', res=result)
        except Exception as e:
            return render_template('predictions.html', error=str(e))
    return render_template('predictions.html')


if __name__ == '__main__':
    app.run(debug=True)
