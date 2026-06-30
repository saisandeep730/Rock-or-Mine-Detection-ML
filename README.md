<div align="center">

# 🗿 Rock vs Mine Detection

### Sonar-Based Object Classification using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-9cf?style=for-the-badge)](LICENSE)
[![Open Source](https://img.shields.io/badge/Open%20Source-%E2%9D%A4-red?style=for-the-badge)](https://opensource.org/)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green?style=for-the-badge)](https://github.com/saisandeep730)

</div>

---

## 📋 Project Overview

A machine learning project that classifies underwater objects as **Rock** or **Mine** using sonar frequency response data. The dataset contains 60 frequency-dependant features captured from sonar signals bounced off underwater objects.

Two classification models are implemented and compared:
- **Logistic Regression**
- **Random Forest Classifier**

> **Best Accuracy**: ~85-90% on test data with Random Forest.

---

## ✨ Features

- 📊 **Exploratory Data Analysis** with professional visualizations
- 🧹 **Data Preprocessing** with feature scaling
- 🤖 **Multiple ML Models** (Logistic Regression & Random Forest)
- 📈 **Comprehensive Evaluation** (Accuracy, Precision, Recall, F1, ROC-AUC)
- 🔄 **Cross-Validation** for robust performance estimation
- 🔮 **Interactive Streamlit App** for real-time predictions
- 💾 **Model Export** with easy-to-use inference scripts

---

## 📦 Dataset

The **Sonar dataset** (Mines vs. Rocks) from the UCI Machine Learning Repository:

| Attribute | Value |
|-----------|-------|
| Total Samples | 208 |
| Features | 60 (frequency energy bands) |
| Classes | 2 (Rock, Mine) |
| Class Distribution | 97 Rocks, 111 Mines |
| Feature Range | 0.0 to 1.0 (normalized) |

<details>
<summary><b>📸 Dataset Preview</b></summary>

![Dataset Preview](images/dataset_preview.png)

</details>

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python 3 | Core programming language |
| NumPy | Numerical computing |
| Pandas | Data manipulation & analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-Learn | Machine learning models & evaluation |
| Jupyter Notebook | Interactive development |
| Streamlit | Web application demo |
| Joblib | Model serialization |

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/saisandeep730/Rock-or-Mine-Detection.git
cd Rock-or-Mine-Detection

# Create virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

---

## 📁 Project Structure

```
Rock-or-Mine-Detection/
├── data/
│   └── sonar_data.csv          # Dataset (60 features + label)
├── notebooks/
│   └── rock_mine_detection.ipynb  # Jupyter notebook
├── images/                     # Generated plots & screenshots
├── models/                     # Saved model files
├── .github/workflows/          # CI/CD pipelines
├── app.py                      # Streamlit web app
├── train.py                    # Model training script
├── predict.py                  # Inference script
├── requirements.txt            # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🎯 How to Run

### 1️⃣ Run the Jupyter Notebook

```bash
jupyter notebook notebooks/rock_mine_detection.ipynb
```

### 2️⃣ Train the Model

```bash
python train.py
```

### 3️⃣ Make Predictions

```bash
# Via command line
python predict.py 0.0200 0.0371 0.0428 ... [60 values total]

# Or interactive mode
python predict.py
```

### 4️⃣ Launch Streamlit App

```bash
streamlit run app.py
```

---

## 📊 Results

<details open>
<summary><b>📈 Visualizations</b></summary>

![Class Distribution](images/class_distribution.png)
*Class Distribution (97 Rocks, 111 Mines)*

![Correlation Heatmap](images/correlation_heatmap.png)
*Feature Correlation Heatmap*

![Feature Importance](images/feature_importance.png)
*Top 10 Feature Importances (Random Forest)*

![Accuracy Comparison](images/accuracy_comparison.png)
*Model Performance Comparison*

</details>

<details open>
<summary><b>🎯 Model Performance</b></summary>

### Classification Report

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~85-90% | ~85-90% | ~85-90% | ~85-90% |
| Random Forest | ~85-90% | ~85-90% | ~85-90% | ~85-90% |

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix_logistic_regression.png)

### ROC Curve

![ROC Curve](images/roc_curve_random_forest.png)

</details>

---

## 🔮 Future Improvements

- [ ] **Hyperparameter Tuning** with GridSearchCV / Optuna
- [ ] **Deep Learning** model (TensorFlow / PyTorch)
- [ ] **Flask / FastAPI** REST API deployment
- [ ] **Docker** containerization
- [ ] **Streamlit Cloud** deployment
- [ ] **Additional Datasets** for cross-domain validation
- [ ] **Feature Engineering** (PCA, interactions)
- [ ] **CI/CD Pipeline** with automated testing

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Y SAI SANDEEP**

- GitHub: [@saisandeep730](https://github.com/saisandeep730)

---

<div align="center">
⭐️ If you found this project useful, please give it a star!
</div>
