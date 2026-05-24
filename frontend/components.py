"""
Reusable Streamlit UI components.

Each function renders one logical section of the UI.
Keeping them here means app.py stays readable as a high-level
description of the page layout.
"""

import sys
from pathlib import Path

# ensure project root is on sys.path regardless of how streamlit is invoked
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from io import BytesIO

import requests
import streamlit as st
from PIL import Image

from frontend.api_client import HealthStatus, SearchResponse, image_url


def render_health_badge(status: HealthStatus) -> None:
    """
    Shows a green/red status indicator in the sidebar.
    Displayed on every render so users know if the backend is live.
    """
    if not status.reachable:
        st.sidebar.error("Backend unreachable — start `python main.py`")
        return

    st.sidebar.success("Backend online")
    st.sidebar.caption(
        f"**Model:** {status.model}  \n"
        f"**Index:** {status.index_type}  \n"
        f"**Vectors:** {status.index_size:,}"
    )


def render_query_image(image_bytes: bytes, filename: str) -> None:
    """Displays the uploaded query image with a caption."""
    img = Image.open(BytesIO(image_bytes))
    st.image(img, caption=f"Query: {filename}", use_column_width=True)


def render_results(response: SearchResponse, cols: int = 5) -> None:
    """
    Renders the top-K results in a responsive grid.

    Each cell shows:
      - the retrieved image
      - rank and similarity score (colour-coded)
      - class label from the directory name

    cols: number of columns in the grid.
          5 is good for desktop; reduce to 3 for narrower layouts.
    """
    st.markdown(
        f"**{len(response.results)} results** — "
        f"server latency: **{response.query_time_ms:.0f} ms**"
    )
    st.divider()

    grid = st.columns(cols)

    for result in response.results:
        col = grid[(result.rank - 1) % cols]

        with col:
            # fetch image bytes from the API
            img_resp = requests.get(image_url(result.image_id), timeout=10)
            if img_resp.status_code == 200:
                img = Image.open(BytesIO(img_resp.content))
                st.image(img, use_column_width=True)
            else:
                st.warning(f"Image {result.image_id} not found")

            # score badge — colour reflects similarity strength
            score = result.score
            if score >= 0.90:
                badge = f"🟢 {score:.3f}"
            elif score >= 0.70:
                badge = f"🟡 {score:.3f}"
            else:
                badge = f"🔴 {score:.3f}"

            st.caption(
                f"**#{result.rank}** {result.label}  \n"
                f"Score: {badge}"
            )


def render_score_chart(response: SearchResponse) -> None:
    """
    Horizontal bar chart of similarity scores for all results.
    Gives an at-a-glance view of how scores drop off across ranks.
    """
    import pandas as pd

    df = pd.DataFrame([
        {
            "rank":  f"#{r.rank} {r.label}",
            "score": r.score,
        }
        for r in response.results
    ])

    st.bar_chart(df.set_index("rank")["score"], height=260)


def render_sidebar_controls() -> dict:
    """
    Sidebar controls — returns a dict of current user settings.
    Isolating controls here means app.py reads the values without
    knowing which widget produced them.
    """
    st.sidebar.markdown("### Search settings")

    k = st.sidebar.slider(
        "Results (K)",
        min_value=1,
        max_value=20,
        value=10,
        help="Number of similar images to retrieve.",
    )

    show_chart = st.sidebar.checkbox(
        "Show score chart",
        value=True,
        help="Bar chart of similarity scores across all results.",
    )

    cols = st.sidebar.select_slider(
        "Grid columns",
        options=[3, 4, 5],
        value=5,
    )

    return {"k": k, "show_chart": show_chart, "cols": cols}