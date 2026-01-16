import io
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def load_sample_data(n_samples: int = 15079):
    np.random.seed(42)
    data = {
        "Customer ID": range(1, n_samples + 1),
        "Gender": np.random.choice(["Male", "Female"], n_samples),
        "Age": np.random.randint(18, 70, n_samples),
        "Annual Income": np.random.randint(15, 137, n_samples),
        "Spending Score": np.random.randint(1, 100, n_samples),
    }
    return pd.DataFrame(data)


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None):
    if file_bytes is None:
        return None
    return pd.read_csv(io.BytesIO(file_bytes))


def get_numeric_columns(df):
    """Tự động phát hiện cột số để giảm hard-code."""
    return df.select_dtypes(include=["number"]).columns.tolist()
