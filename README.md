# Breast Cancer Prediction System

A machine learning system that predicts whether a breast tumor is benign or malignant using logistic regression.

## Dataset

Uses the Wisconsin Breast Cancer dataset with 30 features computed from cell nucleus characteristics.

## Features

- Logistic regression model
- Feature scaling with StandardScaler
- Interactive Streamlit web interface
- Real-time predictions with confidence scores

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Train the model:
```bash
python train_model.py
```

2. Run the web app:
```bash
streamlit run app.py
```

## Model Performance

The model achieves high accuracy on the test set (typically >95%).

## Disclaimer

This is a prediction tool for educational purposes. Always consult medical professionals for actual diagnosis.
