from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
import pandas as pd


def perform_dbscan(X_reduced, eps=0.5, min_samples=5):
    """Chạy thuật toán DBSCAN."""
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_reduced)
    return clusters


def calculate_metrics(X_reduced, clusters):
    """Tính toán các chỉ số đánh giá."""
    # Lọc bỏ nhiễu (-1) khi tính toán để kết quả chính xác hơn cho các cụm
    if len(set(clusters)) > 1:
        sil_score = silhouette_score(X_reduced, clusters)
        db_score = davies_bouldin_score(X_reduced, clusters)

        # Đếm số cụm (trừ nhiễu)
        n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        n_noise = list(clusters).count(-1)

        return {
            "silhouette": sil_score,
            "davies_bouldin": db_score,
            "n_clusters": n_clusters,
            "n_noise": n_noise,
        }
    return None
