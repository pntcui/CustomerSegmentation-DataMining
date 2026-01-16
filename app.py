import streamlit as st
import pandas as pd
import numpy as np

# Import modules
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import DimensionalityReducer
from src.clustering import perform_dbscan, calculate_metrics
from src.utils import plot_clusters, generate_cluster_summary

# --- CONFIG ---
st.set_page_config(page_title="Customer Segmentation", layout="wide", page_icon="🛍️")
st.title("Phân Cụm Khách Hàng")

# --- 1. LOAD DATA ---
st.sidebar.header("1. Dữ Liệu")
uploaded_file = st.sidebar.file_uploader("Tải file CSV", type=["csv"])
df = load_data(uploaded_file)

if df is not None:
    st.sidebar.success(f"Đã tải: {df.shape[0]} dòng.")

    # --- CHỌN CỘT DỮ LIỆU ---
    st.sidebar.subheader("Chọn thuộc tính phân cụm")

    all_cols = [c for c in df.columns if "ID" not in c]

    default_cols = [
        c for c in all_cols if c in ["Age", "Annual Income", "Spending Score"]
    ]

    feature_cols = st.sidebar.multiselect(
        "Chọn đặc trưng (Features):", options=all_cols, default=default_cols
    )

    if not feature_cols:
        st.warning("Hãy chọn ít nhất 1 cột (Ví dụ: Annual Income, Spending Score)")
        st.stop()

    # --- 2. PREPROCESSING ---
    try:
        X_scaled, df_processed = preprocess_data(df, feature_cols)
    except Exception as e:
        st.error(f"Lỗi xử lý dữ liệu: {e}")
        st.stop()

    # --- 3. GIẢM CHIỀU ---
    st.sidebar.header("2. Thuật toán")
    method = st.sidebar.selectbox(
        "Phương pháp giảm chiều:", ["PCA", "UMAP", "Stacked Autoencoder"]
    )

    reducer = DimensionalityReducer(n_components=2)

    if method == "PCA":
        reduced_data = reducer.run_pca(X_scaled)
    elif method == "UMAP":
        n_neighbors = st.sidebar.slider("n_neighbors", 2, 50, 15)
        min_dist = st.sidebar.slider("min_dist", 0.0, 0.99, 0.1)
        reduced_data = reducer.run_umap(X_scaled, n_neighbors, min_dist)
    elif method == "Stacked Autoencoder":
        epochs = st.sidebar.slider("Epochs", 20, 200, 50)
        with st.spinner("Đang training Autoencoder..."):
            reduced_data, loss = reducer.train_autoencoder(X_scaled, epochs)
        st.line_chart(loss, height=100)

    df_2d = pd.DataFrame(reduced_data, columns=["Dimension 1", "Dimension 2"])

    # --- 4. CLUSTERING ---
    st.sidebar.header("3. DBSCAN")
    eps = st.sidebar.slider("Epsilon (Bán kính)", 0.1, 3.0, 0.5, 0.1)
    min_samples = st.sidebar.slider("Min Samples", 2, 20, 5)

    clusters = perform_dbscan(reduced_data, eps, min_samples)
    df_2d["Cluster"] = clusters

    # --- 5. RESULT ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Biểu đồ Phân Cụm")
        st.pyplot(plot_clusters(df_2d, method))

    with col2:
        st.subheader("Chỉ số đánh giá")
        metrics = calculate_metrics(reduced_data, clusters)
        if metrics:
            st.metric("Số cụm", metrics["n_clusters"])
            st.metric("Điểm nhiễu", metrics["n_noise"])
            st.metric("Silhouette", f"{metrics['silhouette']:.3f}")
            st.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.3f}")
        else:
            st.warning("Chưa tìm thấy cụm. Hãy chỉnh Epsilon!")

    # --- 6. SUMMARY ---
    if metrics and metrics["n_clusters"] > 0:
        st.markdown("---")
        st.subheader("Thống kê trung bình từng nhóm")
        summary = generate_cluster_summary(df_processed, clusters, feature_cols)
        st.dataframe(summary.style.background_gradient(cmap="Blues"))

else:
    st.info("Đang chờ dữ liệu...")
