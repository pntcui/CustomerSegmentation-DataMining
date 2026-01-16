from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler


def preprocess_data(
    df: pd.DataFrame,
    selected_features: List[str],
    missing_strategy: str = "mean",
) -> Tuple[np.ndarray, pd.DataFrame, StandardScaler, SimpleImputer, Dict[str, LabelEncoder]]:
    """Làm sạch dữ liệu, mã hóa, xử lý thiếu, chuẩn hóa và trả về scaler cho bước suy diễn."""
    if missing_strategy not in {"mean", "median"}:
        raise ValueError("missing_strategy phải là 'mean' hoặc 'median'.")

    df_processed = df.copy()
    work_df = pd.DataFrame()
    encoders: Dict[str, LabelEncoder] = {}

    for col in selected_features:
        if col not in df_processed.columns:
            raise KeyError(f"Cột '{col}' không tìm thấy trong file CSV.")

        if pd.api.types.is_numeric_dtype(df_processed[col]):
            work_df[col] = df_processed[col]
        else:
            le = LabelEncoder()
            work_df[col] = le.fit_transform(df_processed[col].astype(str))
            encoders[col] = le
            df_processed[col] = work_df[col]

    imputer = SimpleImputer(strategy=missing_strategy)
    imputed = imputer.fit_transform(work_df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputed)

    return X_scaled, df_processed, scaler, imputer, encoders
