## Repository Structure

- **app/** – Streamlit application for inference
- **models/** – Pre-trained ETI models
- **data/** – Sample input files
- **notebooks/** – Complete model development, training, and evaluation workflow

# ETI: Evaluating Translation Inaccuracies

A deep learning-based NLP application for evaluating machine translation quality by predicting translation accuracy using linguistic features and regression models.

---

## Problem Statement

Traditional evaluation metrics such as BLEU often fail to capture the true quality of machine-translated text because they rely heavily on lexical overlap.

ETI addresses this challenge by combining multiple evaluation metrics with machine learning models to provide a more reliable estimate of translation quality that better aligns with human judgment.

---

## Key Features

- Upload source, machine-translated, and reference text files
- Calculate translation quality metrics:
  - TER
  - LEPOR
  - WER
  - MAE
  - RMSE
  - MSE
- Predict translation quality using trained deep learning models
- Interactive Streamlit web interface
- Compare ETI-Baseline and ETI-5 models

---

## Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Python-Levenshtein

---

## Workflow

Source Text
        ↓
Machine Translation
        ↓
Reference Translation
        ↓
Feature Extraction
        ↓
Metric Calculation
        ↓
Deep Learning Model
        ↓
Translation Quality Prediction

---

## Models

### ETI-Baseline
A baseline regression model trained on evaluation metrics.

### ETI-5
An improved model incorporating multiple linguistic and statistical features to enhance prediction accuracy.

---

## Project Structure

```
ETI/
│
├── app/
├── models/
├── data/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation

```bash
git clone https://github.com/yourusername/ETI.git
cd ETI
pip install -r requirements.txt
```

---

## Run

```bash
streamlit run app.py
```

---

## Sample Input

The application accepts three files:

- Source Text
- Machine Translation
- Human Reference Translation

---

## Sample Output

The application displays:

- TER
- LEPOR
- WER
- MAE
- RMSE
- MSE

along with predictions from

- ETI-Baseline
- ETI-5

---

## Results

The proposed ETI framework improves translation quality estimation by combining traditional evaluation metrics with deep learning models, providing predictions that are more consistent with human evaluation than metric-only approaches.

---

## Future Improvements

- Transformer-based quality estimation
- Support for multilingual datasets
- REST API deployment
- Docker containerization
- Real-time inference

---

## License

This project is intended for academic and educational purposes.