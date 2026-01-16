import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


def plot_clusters(df_2d: pd.DataFrame, method_name: str, new_point=None):
    """Vẽ scatter plot phân cụm và điểm khách hàng mới nếu có."""
    fig, ax = plt.subplots(figsize=(10, 6))

    unique_labels = sorted(df_2d["Cluster"].unique())

    # Palette: xám cho nhiễu -1, tab10 cho cụm.
    noise_color = "#8c8c8c"  # gray
    cluster_labels = [lbl for lbl in unique_labels if lbl != -1]
    cluster_colors = sns.color_palette("tab10", n_colors=max(len(cluster_labels), 1))
    palette = {-1: noise_color}
    palette.update({lbl: cluster_colors[idx] for idx, lbl in enumerate(cluster_labels)})

    sns.scatterplot(
        x="Dimension 1",
        y="Dimension 2",
        hue="Cluster",
        hue_order=unique_labels,
        palette=palette,
        data=df_2d,
        s=80,
        alpha=0.85,
        edgecolor="k",
        ax=ax,
    )

    if new_point is not None:
        ax.scatter(
            new_point[0],
            new_point[1],
            marker="X",
            s=140,
            c="red",
            edgecolor="white",
            linewidth=1.5,
            label="Khách hàng mới",
        )

    ax.set_title(f"DBSCAN trên không gian {method_name}")
    ax.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def generate_cluster_summary(
    df: pd.DataFrame, clusters, analysis_cols, include_noise: bool = True
) -> pd.DataFrame:
    """Tạo bảng đặc trưng trung bình cho từng cụm, kèm số lượng."""
    df_analyzed = df.copy()
    df_analyzed["Cluster"] = clusters

    if not include_noise:
        df_analyzed = df_analyzed[df_analyzed["Cluster"] != -1]

    cluster_profile = df_analyzed.groupby("Cluster")[analysis_cols].mean().reset_index()
    cluster_counts = df_analyzed["Cluster"].value_counts().reset_index()
    cluster_counts.columns = ["Cluster", "Count"]
    final_summary = pd.merge(cluster_profile, cluster_counts, on="Cluster")
    return final_summary


def plot_feature_distributions(df: pd.DataFrame, numeric_cols: list[str], max_points: int = 4000):
    """Histogram nhanh: lấy mẫu khi dữ liệu quá lớn."""
    if len(df) > max_points:
        df = df.sample(max_points, random_state=42)

    n_cols = min(3, len(numeric_cols)) or 1
    n_rows = int((len(numeric_cols) + n_cols - 1) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols + 1, 3 * n_rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, col in zip(axes, numeric_cols):
        sns.histplot(df[col], kde=True, bins=20, ax=ax, color="#1f77b4")
        ax.set_title(col)
        ax.grid(True, linestyle="--", alpha=0.3)

    for ax in axes[len(numeric_cols) :]:
        ax.axis("off")

    fig.tight_layout()
    return fig
