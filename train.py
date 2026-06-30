import numpy as np
import pandas as pd
import joblib
import os
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings('ignore')

DATA_PATH = 'data/sonar_data.csv'
MODEL_DIR = 'models'
RANDOM_STATE = 42


def load_data(path):
    column_names = [f'Freq_{i}' for i in range(1, 61)] + ['Label']
    df = pd.read_csv(path, header=None, names=column_names)
    X = df.drop('Label', axis=1).values
    y = df['Label'].map({'R': 0, 'M': 1}).values
    return X, y


def train_models(X_train, y_train):
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f'  {name} trained.')
    return trained


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print('Loading data...')
    X, y = load_data(DATA_PATH)
    print(f'  Dataset: {X.shape[0]} samples, {X.shape[1]} features')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f'\nTraining models...')
    models = train_models(X_train_scaled, y_train)

    print(f'\nEvaluating models...')
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(name, model, X_test_scaled, y_test)
        print(f'\n  {name}:')
        for metric, value in results[name].items():
            print(f'    {metric}: {value:.4f}')
        y_pred = model.predict(X_test_scaled)
        print(f'\n{classification_report(y_test, y_pred, target_names=["Rock", "Mine"])}')

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print(f'\nCross-validation scores:')
    for name, model in models.items():
        scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
        print(f'  {name}: {scores.mean():.4f} (+/- {scores.std():.4f})')

    best_name = max(results, key=lambda k: results[k]['f1'])
    best_model = models[best_name]

    joblib.dump(best_model, os.path.join(MODEL_DIR, 'rock_mine_classifier.pkl'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))

    print(f'\nBest model: {best_name}')
    print(f'Model saved to {MODEL_DIR}/rock_mine_classifier.pkl')
    print(f'Scaler saved to {MODEL_DIR}/scaler.pkl')


if __name__ == '__main__':
    main()
