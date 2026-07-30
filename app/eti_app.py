import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import Levenshtein as lev

# Load the trained models
eti_baseline_model = load_model('eti-baseline.h5')
eti_5_model = load_model('eti-5.h5')

# Function to calculate TER (Translation Edit Rate)
def calculate_ter(reference, hypothesis):
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    num_edits = np.sum([1 for r, h in zip(reference_words, hypothesis_words) if r != h])
    avg_reference_length = (len(reference_words) + len(hypothesis_words)) / 2
    return num_edits / avg_reference_length if avg_reference_length > 0 else 0

# Function to calculate LEPOR (Length Penalty, Precision, Recall, Position Difference)
def calculate_lepor(reference, hypothesis):
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    len_ref = len(reference_words)
    len_hyp = len(hypothesis_words)

    if len_hyp == 0 or len_ref == 0:
        return 0.0

    lp = min(1, len_hyp / len_ref)  # Length Penalty
    precision = sum(1 for r, h in zip(reference_words, hypothesis_words) if r == h) / len_hyp
    recall = sum(1 for r, h in zip(reference_words, hypothesis_words) if r == h) / len_ref
    f_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    pos_penalty = 1 - (abs(len_hyp - len_ref) / max(len_hyp, len_ref))

    return lp * f_score * pos_penalty

# Function to calculate WER (Word Error Rate)
def calculate_wer(reference, hypothesis):
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    num_substitutions = np.sum([1 for r, h in zip(reference_words, hypothesis_words) if r != h])
    num_insertions = max(0, len(hypothesis_words) - len(reference_words))
    num_deletions = max(0, len(reference_words) - len(hypothesis_words))
    return (num_substitutions + num_insertions + num_deletions) / len(reference_words) if len(reference_words) > 0 else 0

# Function to calculate MSE, MAE, and RMSE based on edit distance
def calculate_edit_distance_errors(reference, hypothesis):
    edit_distance = lev.distance(reference, hypothesis)
    mse = (edit_distance / len(reference)) ** 2
    mae = edit_distance / len(reference)
    rmse = np.sqrt(mse)
    return mse, mae, rmse

# Function to calculate metrics (TER, LEPOR, WER, MSE, MAE, RMSE)
def calculate_metrics(reference, machine_translated):
    ter = calculate_ter(reference, machine_translated)
    lepor = calculate_lepor(reference, machine_translated)
    wer = calculate_wer(reference, machine_translated)
    mse, mae, rmse = calculate_edit_distance_errors(reference, machine_translated)
    return ter, lepor, wer, mse, mae, rmse

# Function to preprocess input data
def preprocess_data(metrics):
    scaler = MinMaxScaler()
    metrics_normalized = scaler.fit_transform(metrics.reshape(1, -1))
    return metrics_normalized

# Function to generate predictions
def generate_predictions(metrics_normalized):
    eti_baseline_prediction = eti_baseline_model.predict(metrics_normalized)
    eti_5_prediction = eti_5_model.predict(metrics_normalized)
    return eti_baseline_prediction, eti_5_prediction

# Streamlit GUI
st.title("ETI: Evaluating Translation Inaccuracies")

# Upload input files
st.header("Upload Input Files")
human_translated_file = st.file_uploader("Upload Human Translated File", type=["txt"])
source_file = st.file_uploader("Upload Source File (English)", type=["txt"])
machine_translated_file = st.file_uploader("Upload Machine Translated File", type=["txt"])

# Process input files
if human_translated_file and source_file and machine_translated_file:
    # Read the contents of the files
    human_translated_text = human_translated_file.read().decode("utf-8")
    source_text = source_file.read().decode("utf-8")
    machine_translated_text = machine_translated_file.read().decode("utf-8")

    # Split the texts into sentences
    human_translated_sentences = human_translated_text.split('\n')
    source_sentences = source_text.split('\n')
    machine_translated_sentences = machine_translated_text.split('\n')

    # Ensure all lists have the same length
    max_length = max(len(human_translated_sentences), len(source_sentences), len(machine_translated_sentences))
    human_translated_sentences += [""] * (max_length - len(human_translated_sentences))
    source_sentences += [""] * (max_length - len(source_sentences))
    machine_translated_sentences += [""] * (max_length - len(machine_translated_sentences))

    # Initialize a list to store results
    results = []

    # Process each sentence
    for ref, src, hyp in zip(human_translated_sentences, source_sentences, machine_translated_sentences):
        if ref.strip() and src.strip() and hyp.strip():  # Ensure none of the sentences are empty
            # Calculate metrics
            ter, lepor, wer, mse, mae, rmse = calculate_metrics(ref, hyp)

            # Preprocess data
            metrics = np.array([ter, lepor, wer, mse, mae, rmse])
            metrics_normalized = preprocess_data(metrics)

            # Generate predictions
            eti_baseline_prediction, eti_5_prediction = generate_predictions(metrics_normalized)

            # Store the results
            results.append({
                "Source Text": src,
                "Reference Text": ref,
                "Machine Translated Text": hyp,
                "TER": ter,
                "LEPOR": lepor,
                "WER": wer,
                "MSE": mse,
                "MAE": mae,
                "RMSE": rmse,
                "ETI-5 Prediction": eti_5_prediction[0],
                "ETI-Baseline Prediction": eti_baseline_prediction[0]
            })

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    # Display the DataFrame
    st.dataframe(results_df)

    # Provide a download link for the CSV file
    st.download_button(
        label="Download Results as CSV",
        data=results_df.to_csv().encode('utf-8'),
        file_name="results.csv",
        mime="text/csv"
    )
