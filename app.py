import pandas as pd
import streamlit as st

from src.clustering import assign_new_customer, cluster_data, evaluate_clustering
from src.data_loader import get_numeric_columns, load_data
from src.models import reduce_dimension
from src.preprocessing import preprocess_data
from src.utils import (
    generate_cluster_summary,
    plot_clusters,
    plot_feature_distributions,
)

CONFIG = {
    "umap": {"n_neighbors": (5, 80, 15, 1), "min_dist": (0.0, 0.99, 0.1, 0.01)},
    "ae": {
        "epochs": (10, 120, 30, 5),
        "batch_size": (8, 128, 32, 8),
        "lr": (0.0005, 0.05, 0.01, 0.0005),
    },
    "dbscan": {"eps": (0.1, 5.0, 0.6, 0.1), "min_samples": (2, 50, 6, 1)},
    "knn": (3, 50, 7, 1),
    "plots": {"max_points": 4000},
}

st.set_page_config(page_title="Customer Segmentation", layout="wide", page_icon="🛍️")
st.title("Phân Cụm Khách Hàng")
st.caption(
    "Chuẩn hoá → giảm chiều (PCA/UMAP/AE) → DBSCAN → gán khách mới."
)


def sidebar_controls(df: pd.DataFrame):
    st.sidebar.header("1. Dữ liệu")
    missing_strategy = st.sidebar.radio("Xử lý thiếu", ["mean", "median"], index=0)

    numeric_cols = get_numeric_columns(df)
    default_cols = numeric_cols  # chọn toàn bộ cột số mặc định để auto load

    feature_cols = st.sidebar.multiselect(
        "Chọn đặc trưng số", options=numeric_cols, default=default_cols
    )

    st.sidebar.header("2. Giảm chiều")
    method = st.sidebar.selectbox("Phương pháp", ["PCA", "UMAP", "Stacked Autoencoder"])
    umap_params = None
    ae_params = None
    if method == "UMAP":
        umap_params = {
            "n_neighbors": st.sidebar.slider("n_neighbors", *CONFIG["umap"]["n_neighbors"]),
            "min_dist": st.sidebar.slider("min_dist", *CONFIG["umap"]["min_dist"]),
        }
    if method == "Stacked Autoencoder":
        ae_params = {
            "epochs": st.sidebar.slider("Epochs", *CONFIG["ae"]["epochs"]),
            "batch_size": st.sidebar.slider("Batch size", *CONFIG["ae"]["batch_size"]),
            "lr": st.sidebar.slider("Learning rate", *CONFIG["ae"]["lr"]),
        }

    st.sidebar.header("3. DBSCAN")
    eps = st.sidebar.slider("Epsilon (bán kính)", *CONFIG["dbscan"]["eps"])
    min_samples = st.sidebar.slider("Min samples", *CONFIG["dbscan"]["min_samples"])

    st.sidebar.header("4. Gán khách hàng mới")
    k_neighbors = st.sidebar.slider("k láng giềng (k-NN)", *CONFIG["knn"])

    return feature_cols, missing_strategy, method, umap_params, ae_params, eps, min_samples, k_neighbors


def metric_explanation():
    st.markdown(
        "- Silhouette: ~1 tốt, ~0 trộn, <0 gán sai.\n"
        "- Davies–Bouldin: thấp là tốt."
    )


def main():
    uploaded_file = st.sidebar.file_uploader("Tải file CSV", type=["csv"])
    file_bytes = uploaded_file.getvalue() if uploaded_file else None
    df = load_data(file_bytes)
    if df is None:
        st.info("Tải CSV để hiển thị và phân cụm dữ liệu.")
        return
    st.sidebar.success(f"Dữ liệu có {df.shape[0]} dòng, {df.shape[1]} cột.")

    feature_cols, missing_strategy, method, umap_params, ae_params, eps, min_samples, k_neighbors = sidebar_controls(df)

    if not feature_cols:
        st.warning("Chọn ít nhất 1 cột số.")
        return

    st.subheader("Khảo sát dữ liệu")
    st.dataframe(df.head())
    st.write("Thống kê đặc trưng đã chọn")
    st.dataframe(df[feature_cols].describe().T)
    st.pyplot(plot_feature_distributions(df, feature_cols, max_points=CONFIG["plots"]["max_points"]))

    try:
        X_scaled, df_processed, scaler, _imputer, _encoders = preprocess_data(
            df, feature_cols, missing_strategy
        )
    except Exception as exc:
        st.error(f"Lỗi xử lý dữ liệu: {exc}")
        return

    with st.spinner("Giảm chiều..."):
        reduced_data, reducer_info = reduce_dimension(
            X_scaled,
            method=method,
            n_components=2,
            umap_params=umap_params,
            ae_params=ae_params,
        )

    if reducer_info.get("method") == "Autoencoder":
        st.line_chart(reducer_info.get("losses", []), height=140)

    clusters, dbscan_model = cluster_data(reduced_data, eps=eps, min_samples=min_samples)
    df_2d = pd.DataFrame(reduced_data, columns=["Dimension 1", "Dimension 2"])
    df_2d["Cluster"] = clusters

    col_plot, col_metrics = st.columns([2.2, 1])
    with col_plot:
        st.subheader("Phân cụm DBSCAN")
        st.pyplot(plot_clusters(df_2d, method))

    with col_metrics:
        st.subheader("Chỉ số đánh giá")
        metrics = evaluate_clustering(reduced_data, clusters)
        if metrics is None:
            st.warning("DBSCAN chưa ra cụm. Điều chỉnh eps/min_samples.")
        else:
            st.metric("Số cụm", metrics["n_clusters"])
            st.metric("Điểm nhiễu", metrics["n_noise"])
            st.metric("Silhouette", f"{metrics['silhouette']:.3f}")
            st.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.3f}")
            metric_explanation()

    st.markdown("---")
    st.subheader("Đặc trưng trung bình theo cụm")
    summary = generate_cluster_summary(df_processed, clusters, feature_cols)
    st.dataframe(summary.style.background_gradient(cmap="Blues"))

    st.markdown("---")
    st.subheader("Gán khách hàng mới (không huấn luyện lại DBSCAN)")
    st.caption(
        "DBSCAN không predict; dùng k-NN trong 2D. Điểm xa mật độ sẽ gán -1."
    )

    defaults = df[feature_cols].median(numeric_only=True).to_dict()
    with st.form("new_customer"):
        cols = st.columns(min(3, len(feature_cols)) or 1)
        new_values = {}
        for idx, col_name in enumerate(feature_cols):
            col_stream = cols[idx % len(cols)]
            new_values[col_name] = col_stream.number_input(
                col_name,
                value=float(defaults.get(col_name, 0.0)),
                step=1.0,
                format="%.3f",
            )
        submitted = st.form_submit_button("Gán cụm cho khách hàng mới")

    new_point = None
    if submitted:
        new_df = pd.DataFrame([new_values])
        label, new_point, reason = assign_new_customer(
            new_df,
            feature_cols,
            scaler,
            reducer_info,
            reduced_data,
            clusters,
            eps,
            k_neighbors,
        )
        st.success(f"Khách hàng mới thuộc cụm: {label}")
        st.info(reason)

    if new_point is not None:
        st.pyplot(plot_clusters(df_2d, method, new_point=new_point))

if __name__ == "__main__":
    main()
