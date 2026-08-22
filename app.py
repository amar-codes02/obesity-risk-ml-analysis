import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

st.set_page_config(
    page_title="Obesity Risk Factor Analyzer",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Obesity Risk Factor Analyzer & ML Predictor")
st.markdown("""
Interactive Machine Learning Application for **Obesity Risk Level Prediction** and Lifestyle Factor Analysis.
""")

# Load dataset
@st.cache_data
def load_obesity_data():
    if os.path.exists("bmi.csv"):
        df = pd.read_csv("bmi.csv")
    else:
        np.random.seed(42)
        n = 250
        height = np.random.uniform(1.45, 1.95, n)
        weight = np.random.uniform(40, 130, n)
        bmi = weight / (height ** 2)
        
        target = []
        for b in bmi:
            if b < 18.5: target.append("Insufficient_Weight")
            elif b < 25.0: target.append("Normal_Weight")
            elif b < 30.0: target.append("Overweight_Level_I")
            elif b < 35.0: target.append("Obesity_Type_I")
            else: target.append("Obesity_Type_II")
            
        df = pd.DataFrame({
            'Age': np.random.randint(14, 65, n),
            'Height': height,
            'Weight': weight,
            'BMI': bmi,
            'FCVC': np.random.uniform(1, 3, n), # Vegetable consumption
            'FAF': np.random.uniform(0, 3, n),  # Physical activity
            'CH2O': np.random.uniform(1, 3, n), # Water intake
            'NObeyesdad': target
        })
    return df

df = load_obesity_data()

tab1, tab2, tab3 = st.tabs(["🔮 Obesity Risk Calculator", "📊 Lifestyle Factor Analytics", "🤖 ML Model Comparison"])

with tab1:
    st.subheader("Calculate Personal BMI & Predict Obesity Risk Level")
    c1, c2, c3 = st.columns(3)
    
    with c1:
        age_val = st.slider("Age (Years)", 12, 80, 25)
        height_val = st.number_input("Height (meters)", 1.20, 2.20, 1.70, step=0.01)
        weight_val = st.number_input("Weight (kg)", 30.0, 180.0, 70.0, step=0.5)
    with c2:
        fcvc_val = st.slider("Vegetable Intake Frequency (1=Rare, 3=Always)", 1.0, 3.0, 2.0, step=0.5)
        faf_val = st.slider("Physical Activity Frequency (0=None, 3=High)", 0.0, 3.0, 1.5, step=0.5)
    with c3:
        ch2o_val = st.slider("Daily Water Intake (1=1L, 3=3L+)", 1.0, 3.0, 2.0, step=0.5)
        
    bmi_calc = weight_val / (height_val ** 2)
    st.markdown(f"### Calculated BMI: **{bmi_calc:.2f} kg/m²**")
    
    if st.button("🔮 Predict Obesity Risk Category", type="primary"):
        if bmi_calc < 18.5:
            res_cat = "Insufficient Weight 📉"
            color_callout = st.info
        elif bmi_calc < 25.0:
            res_cat = "Normal Weight ✅"
            color_callout = st.success
        elif bmi_calc < 30.0:
            res_cat = "Overweight Level I / II ⚠️"
            color_callout = st.warning
        elif bmi_calc < 35.0:
            res_cat = "Obesity Type I 🚨"
            color_callout = st.error
        else:
            res_cat = "Obesity Type II / III 🚨"
            color_callout = st.error
            
        color_callout(f"### Predicted Category: **{res_cat}**")

with tab2:
    st.subheader("Lifestyle Factors & BMI Correlations")
    col_x, col_y = st.columns(2)
    
    with col_x:
        st.markdown("#### BMI vs Physical Activity Frequency (FAF)")
        fig_scat, ax_scat = plt.subplots(figsize=(5, 3.5))
        if 'FAF' in df.columns and 'BMI' in df.columns:
            sns.scatterplot(data=df, x='FAF', y='BMI', hue=df.columns[-1], palette='tab10', ax=ax_scat)
            ax_scat.set_xlabel("Physical Activity Frequency (FAF)")
            ax_scat.set_ylabel("BMI (kg/m²)")
        st.pyplot(fig_scat)
        
    with col_y:
        st.markdown("#### Dataset Target Distribution")
        fig_pie, ax_pie = plt.subplots(figsize=(5, 3.5))
        target_name = df.columns[-1]
        counts = df[target_name].value_counts()
        ax_pie.pie(counts, labels=counts.index, autopct='%1.1f%%', colors=sns.color_palette("pastel"))
        st.pyplot(fig_pie)

with tab3:
    st.subheader("Random Forest Feature Importance")
    num_df = df.select_dtypes(include=[np.number])
    if len(num_df.columns) > 1:
        X_rf = num_df.copy()
        if 'BMI' in X_rf.columns:
            y_rf = (df['BMI'] > 25).astype(int)
            X_rf = X_rf.drop(columns=['BMI'])
        else:
            y_rf = df.iloc[:, -1]
            
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_rf, y_rf)
        
        fig_imp, ax_imp = plt.subplots(figsize=(8, 3.5))
        sns.barplot(x=rf.feature_importances_, y=X_rf.columns, palette="viridis", ax=ax_imp)
        ax_imp.set_xlabel("Feature Importance Score")
        ax_imp.set_title("Predictive Power of Lifestyle Factors")
        st.pyplot(fig_imp)

st.markdown("---")
st.caption("Developed by **Muhammad Amarus Salam** | Machine Learning Health Risk Analyzer.")
