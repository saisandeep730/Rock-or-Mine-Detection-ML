import streamlit as st
import numpy as np
import joblib
import os

MODEL_PATH = 'models/rock_mine_classifier.pkl'
SCALER_PATH = 'models/scaler.pkl'


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error('Model not found. Run train.py first.')
        st.stop()
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def main():
    st.set_page_config(
        page_title='Rock vs Mine Detector',
        page_icon='🗿',
        layout='centered'
    )

    st.title('🗿 Rock vs Mine Detection')
    st.markdown('Classify underwater objects using sonar frequency data.')

    model, scaler = load_model()

    with st.sidebar:
        st.header('About')
        st.info(
            'This model uses 60 sonar frequency features to classify '
            'underwater objects as **Rock** or **Mine**.'
        )
        st.header('Instructions')
        st.markdown(
            'Adjust the 60 frequency sliders below, then click **Predict**.'
        )

    st.subheader('Sonar Frequency Features')
    cols = st.columns(3)
    features = []
    for i in range(60):
        col_idx = i % 3
        with cols[col_idx]:
            val = st.slider(
                f'Freq {i+1}',
                min_value=0.0, max_value=1.0,
                value=0.05, step=0.001,
                format='%.3f',
                key=f'freq_{i}'
            )
            features.append(val)

    if st.button('🔍 Predict', type='primary', use_container_width=True):
        input_array = np.array(features).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]

        if pred == 1:
            st.success(f'### Prediction: **Mine** 💣')
        else:
            st.success(f'### Prediction: **Rock** 🪨')

        st.metric('Confidence Score', f'{proba[pred]:.4f} ({proba[pred]*100:.2f}%)')

        col1, col2 = st.columns(2)
        col1.metric('Rock Probability', f'{proba[0]:.2%}')
        col2.metric('Mine Probability', f'{proba[1]:.2%}')

    st.markdown('---')
    st.caption('Built with Streamlit & Scikit-Learn')


if __name__ == '__main__':
    main()
