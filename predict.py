import numpy as np
import joblib
import sys

MODEL_PATH = 'models/rock_mine_classifier.pkl'
SCALER_PATH = 'models/scaler.pkl'


def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict(model, scaler, features):
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    pred = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0]
    class_label = 'Mine' if pred == 1 else 'Rock'
    confidence = proba[pred]
    return class_label, confidence


def main():
    if len(sys.argv) > 1:
        try:
            features = [float(x) for x in sys.argv[1:]]
        except ValueError:
            print('Error: All features must be numeric.')
            sys.exit(1)

        if len(features) != 60:
            print(f'Error: Expected 60 features, got {len(features)}.')
            sys.exit(1)
    else:
        print('Enter 60 sonar frequency feature values (comma or space separated):')
        user_input = input('>> ').strip()
        parts = user_input.replace(',', ' ').split()
        try:
            features = [float(x) for x in parts]
        except ValueError:
            print('Error: All features must be numeric.')
            sys.exit(1)
        if len(features) != 60:
            print(f'Error: Expected 60 features, got {len(features)}.')
            sys.exit(1)

    model, scaler = load_model()
    label, confidence = predict(model, scaler, features)

    print(f'\nPrediction: {label}')
    print(f'Confidence: {confidence:.4f} ({confidence*100:.2f}%)')


if __name__ == '__main__':
    main()
