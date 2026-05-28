import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def render_score_distribution(scores):

    if not scores:
        st.info("No scores available.")
        return

    fig, ax = plt.subplots(figsize=(6, 3))

    # dark background
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    # histogram
    n, bins, patches = ax.hist(
        scores,
        bins=12,
        edgecolor="#0f172a",
        linewidth=1,
        alpha=0.9
    )

    # gradient-style coloring
    for value, patch in zip(bins, patches):

        if value >= 0.9:
            patch.set_facecolor("#22c55e")

        elif value >= 0.75:
            patch.set_facecolor("#3b82f6")

        elif value >= 0.6:
            patch.set_facecolor("#f59e0b")

        else:
            patch.set_facecolor("#ef4444")

    # average line
    avg_score = np.mean(scores)

    ax.axvline(
        avg_score,
        linestyle="--",
        linewidth=2,
        color="#f8fafc",
        label=f"avg = {avg_score:.2f}"
    )

    # labels
    ax.set_title(
        "Similarity Score Distribution",
        fontsize=13,
        fontweight="bold",
        color="white",
        pad=12
    )

    ax.set_xlabel(
        "Cosine Similarity",
        fontsize=10,
        color="#cbd5e1"
    )

    ax.set_ylabel(
        "Images",
        fontsize=10,
        color="#cbd5e1"
    )

    # ticks
    ax.tick_params(
        colors="#94a3b8",
        labelsize=9
    )

    # grid
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.2
    )

    # remove top/right borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # subtle border color
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")

    # legend
    legend = ax.legend(
        facecolor="#1e293b",
        edgecolor="#334155",
        fontsize=8
    )

    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)