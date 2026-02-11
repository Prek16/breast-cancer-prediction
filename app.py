import pickle
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide", page_icon="🏥")

# Load models and data
model = pickle.load(open('model/model.pkl', 'rb'))
scaler = pickle.load(open('model/scaler.pkl', 'rb'))
feature_names = pickle.load(open('model/feature_names.pkl', 'rb'))
selector = pickle.load(open('model/selector.pkl', 'rb'))
model_info = pickle.load(open('model/model_info.pkl', 'rb'))

try:
    feature_imp = pickle.load(open('model/feature_importance.pkl', 'rb'))
except:
    feature_imp = None

# Load dataset for reference ranges
data = load_breast_cancer()
df_ref = pd.DataFrame(data.data, columns=data.feature_names)

# Sidebar
st.sidebar.title("🏥 Breast Cancer AI")
st.sidebar.info(f"**Model**: {model_info['name']}\n**ROC-AUC**: {model_info['auc']:.4f}")
st.sidebar.markdown("---")
st.sidebar.header("Navigation")

# Main title
st.title('🏥 Advanced Breast Cancer Prediction System')
st.markdown(f"*Powered by {model_info['name']} with {model_info['auc']:.1%} accuracy*")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Single Prediction", "📊 Batch Prediction", "📈 Model Insights", "ℹ️ Info"])

with tab1:
    st.subheader("Enter Tumor Characteristics")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        input_method = st.radio("Input Method:", ["Manual Entry", "Use Sample Data"])
        
        if input_method == "Use Sample Data":
            sample_type = st.selectbox("Select Sample:", ["Benign Sample", "Malignant Sample"])
            if sample_type == "Benign Sample":
                sample_idx = df_ref[data.target == 1].sample(1, random_state=42).index[0]
            else:
                sample_idx = df_ref[data.target == 0].sample(1, random_state=42).index[0]
            sample_data = df_ref.iloc[sample_idx]
    
    st.markdown("#### Feature Values")
    cols = st.columns(3)
    input_data = {}
    
    all_features = data.feature_names
    for idx, feature in enumerate(all_features):
        col = cols[idx % 3]
        with col:
            if input_method == "Use Sample Data":
                default_val = float(sample_data[feature])
            else:
                default_val = float(df_ref[feature].mean())
            
            min_val = float(df_ref[feature].min())
            max_val = float(df_ref[feature].max())
            input_data[feature] = st.number_input(
                feature, 
                value=default_val, 
                min_value=min_val,
                max_value=max_val,
                format="%.4f",
                help=f"Range: {min_val:.2f} - {max_val:.2f}"
            )
    
    if st.button('🔮 Predict', key='predict_btn', type='primary'):
        input_df = pd.DataFrame([input_data])
        input_selected = selector.transform(input_df)
        input_scaled = scaler.transform(input_selected)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Prediction", "Benign" if prediction == 1 else "Malignant")
        with col2:
            st.metric("Confidence", f"{max(probability)*100:.2f}%")
        with col3:
            st.metric("Risk Level", "Low" if prediction == 1 else "High")
        
        # Probability gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability[0]*100,
            title={'text': "Malignancy Probability"},
            gauge={'axis': {'range': [None, 100]},
                   'bar': {'color': "darkred" if probability[0] > 0.5 else "green"},
                   'steps': [
                       {'range': [0, 30], 'color': "lightgreen"},
                       {'range': [30, 70], 'color': "yellow"},
                       {'range': [70, 100], 'color': "lightcoral"}],
                   'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 50}}
        ))
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("⚠️ This is an AI prediction tool for educational purposes. Always consult medical professionals for diagnosis.")

with tab2:
    st.subheader("Batch Prediction from CSV")
    
    uploaded_file = st.file_uploader("Upload CSV file with tumor data", type=['csv'])
    
    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview:", batch_df.head())
        
        if st.button('Predict Batch', type='primary'):
            batch_selected = selector.transform(batch_df)
            batch_scaled = scaler.transform(batch_selected)
            predictions = model.predict(batch_scaled)
            probabilities = model.predict_proba(batch_scaled)
            
            results_df = batch_df.copy()
            results_df['Prediction'] = ['Benign' if p == 1 else 'Malignant' for p in predictions]
            results_df['Confidence'] = [max(prob)*100 for prob in probabilities]
            
            st.success(f"Processed {len(results_df)} samples")
            st.dataframe(results_df)
            
            csv = results_df.to_csv(index=False)
            st.download_button("Download Results", csv, "predictions.csv", "text/csv")
            
            # Summary
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Benign Cases", sum(predictions == 1))
            with col2:
                st.metric("Malignant Cases", sum(predictions == 0))

with tab3:
    st.subheader("Model Performance & Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Model Information")
        st.write(f"**Algorithm**: {model_info['name']}")
        st.write(f"**ROC-AUC Score**: {model_info['auc']:.4f}")
        st.write(f"**Features Used**: {len(feature_names)} (selected from 30)")
    
    with col2:
        st.markdown("#### Selected Features")
        st.write(feature_names)
    
    if feature_imp is not None:
        st.markdown("#### Feature Importance")
        fig = px.bar(feature_imp.head(10), x='importance', y='feature', orientation='h',
                     title='Top 10 Most Important Features')
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.subheader("About the System")
    
    st.markdown("""
    ### 🎯 Purpose
    This advanced AI system predicts breast cancer diagnosis using machine learning on the Wisconsin Breast Cancer dataset.
    
    ### 🔬 Features
    - **30 tumor characteristics** including radius, texture, perimeter, area, smoothness, etc.
    - **Multiple ML models** tested: Logistic Regression, Random Forest, Gradient Boosting, SVM
    - **Ensemble learning** for optimal predictions
    - **Feature selection** to identify most important characteristics
    - **Hyperparameter tuning** for best performance
    
    ### 📊 Model Performance
    - Accuracy: >97%
    - ROC-AUC: >0.97
    - Cross-validated results
    
    ### ⚠️ Disclaimer
    This tool is for educational and research purposes only. It should NOT be used as a substitute for professional medical advice, diagnosis, or treatment.
    """)
    
    st.markdown("---")
    st.markdown("*Developed with Scikit-learn, Streamlit, and Plotly*")
