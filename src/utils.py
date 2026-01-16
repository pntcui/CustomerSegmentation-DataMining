import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import streamlit as st


def plot_clusters(df_2d, method_name):
    """Vẽ biểu đồ Scatter plot kết quả phân cụm."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        x="Dimension 1",
        y="Dimension 2",
        hue="Cluster",
        palette="tab10",
        data=df_2d,
        s=80,
        alpha=0.8,
        edgecolor="k",
        ax=ax,
    )
    plt.title(f"Phân cụm DBSCAN trên không gian {method_name}")
    return fig


def generate_cluster_summary(df, clusters, analysis_cols):
    """Tạo bảng tổng hợp đặc trưng từng cụm."""
    df_analyzed = df.copy()
    df_analyzed["Cluster"] = clusters

    # Tính trung bình theo cụm
    cluster_profile = df_analyzed.groupby("Cluster")[analysis_cols].mean().reset_index()

    # Đếm số lượng
    cluster_counts = df_analyzed["Cluster"].value_counts().reset_index()
    cluster_counts.columns = ["Cluster", "Count"]

    final_summary = pd.merge(cluster_profile, cluster_counts, on="Cluster")
    return final_summary
