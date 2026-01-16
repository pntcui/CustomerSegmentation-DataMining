import pandas as pd
import numpy as np


def load_sample_data(n_samples=200):
    """Tạo dữ liệu giả lập cấu trúc chuẩn."""
    np.random.seed(42)
    data = {
        "Customer ID": range(1, n_samples + 1), 
        "Gender": np.random.choice(["Male", "Female"], n_samples),
        "Age": np.random.randint(18, 70, n_samples),
        "Annual Income": np.random.randint(15, 137, n_samples), 
        "Spending Score": np.random.randint(1, 100, n_samples), 
    }
    return pd.DataFrame(data)


def load_data(uploaded_file):
    """Đọc dữ liệu từ file CSV."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return load_sample_data()
