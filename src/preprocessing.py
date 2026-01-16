import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def preprocess_data(df, selected_features):
    df_processed = df.copy()

    training_data = pd.DataFrame()

    for col in selected_features:
        if col not in df_processed.columns:
            raise KeyError(f"Cột '{col}' không tìm thấy trong file CSV.")

        if df_processed[col].dtype == "object":
            le = LabelEncoder()
            training_data[col] = le.fit_transform(df_processed[col].astype(str))

            df_processed[col] = training_data[col]
        else:
            training_data[col] = df_processed[col]

    training_data = training_data.fillna(training_data.mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(training_data)

    return X_scaled, df_processed
