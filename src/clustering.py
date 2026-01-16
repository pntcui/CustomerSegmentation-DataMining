from collections import Counter
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from .models import transform_with_reducer


def cluster_data(X_reduced: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> Tuple[np.ndarray, DBSCAN]:
    """Chạy DBSCAN trên dữ liệu 2D đã giảm chiều."""
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_reduced)
    return labels, model


def evaluate_clustering(
    X_reduced: np.ndarray, clusters: np.ndarray
) -> Optional[Dict[str, float]]:
    """Tính silhouette và Davies–Bouldin; trả về None nếu chưa có cụm hợp lệ."""
    unique_clusters = set(clusters) - {-1}
    if len(unique_clusters) <= 1:
        return None

    sil_score = silhouette_score(X_reduced, clusters)
    db_score = davies_bouldin_score(X_reduced, clusters)
    return {
        "silhouette": sil_score,
        "davies_bouldin": db_score,
        "n_clusters": len(unique_clusters),
        "n_noise": int(np.sum(clusters == -1)),
    }


def assign_new_customer(
    new_customer_df: pd.DataFrame,
    feature_cols: list[str],
    scaler,
    reducer_info: Dict,
    X_reduced: np.ndarray,
    clusters: np.ndarray,
    eps: float,
    k_neighbors: int = 5,
) -> Tuple[int, np.ndarray, str]:
    """Gán khách hàng mới vào cụm hiện có bằng k-NN trong không gian giảm chiều."""
    new_features = new_customer_df[feature_cols].to_numpy()
    new_scaled = scaler.transform(new_features)
    new_reduced = transform_with_reducer(new_scaled, reducer_info)

    n_neighbors = min(max(k_neighbors, 1), len(X_reduced))
    knn = NearestNeighbors(n_neighbors=n_neighbors)
    knn.fit(X_reduced)
    distances, indices = knn.kneighbors(new_reduced)

    neighbor_labels = clusters[indices[0]]
    dense_mask = distances[0] <= eps
    dense_labels = neighbor_labels[dense_mask]

    if dense_labels.size == 0:
        return -1, new_reduced[0], "Điểm mới nằm ngoài vùng mật độ eps nên được coi là nhiễu (-1)."

    non_noise = dense_labels[dense_labels != -1]
    if non_noise.size == 0:
        return -1, new_reduced[0], "Láng giềng gần đều là nhiễu nên điểm mới được gán nhiễu (-1)."

    majority_label = Counter(non_noise.tolist()).most_common(1)[0][0]
    return majority_label, new_reduced[0], "Gán cụm theo láng giềng gần trong vùng mật độ của DBSCAN."
