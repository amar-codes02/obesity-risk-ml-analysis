# ⚖️ Analysis of Obesity Factors Using Machine Learning

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An empirical data science and machine learning project analyzing physical and demographic attributes to classify obesity levels, accompanied by an interactive Streamlit dashboard.

---

## 📌 Project Overview

This project applies supervised machine learning models (Decision Trees, Random Forest, SVM) to evaluate and predict BMI/obesity risk categories (`bmi.csv`).

Key components:
- **Exploratory Data Analysis (EDA)**: Distribution and relationship analysis across gender, height, weight, and obesity labels.
- **Feature Engineering & Preprocessing**: Encoding categorical variables and feature scaling (`StandardScaler`).
- **Interactive Web App**: Streamlit interface (`app.py`) for real-time prediction and visualization.

---

## 📁 Repository Structure

```text
obesity-risk-ml-analysis/
├── obesity_risk_analysis.ipynb  # Main Jupyter notebook for EDA & classification
├── app.py                       # Interactive Streamlit web application
├── bmi.csv                      # Dataset containing physical attributes and labels
├── LICENSE                      # MIT License
└── README.md                    # Project documentation
```

---

## 🛠 Installation & Usage

```bash
git clone https://github.com/amar-codes02/obesity-risk-ml-analysis.git
cd obesity-risk-ml-analysis

pip install numpy pandas matplotlib seaborn scikit-learn streamlit jupyter
```

Run the notebook or launch the Streamlit app:
```bash
jupyter notebook obesity_risk_analysis.ipynb
# or
streamlit run app.py
```

---

## 📄 License

Licensed under the [MIT License](LICENSE).
