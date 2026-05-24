"""
Streamlit application entry point.

Page structure:
  Sidebar   — health badge, search controls
  Main      — title, upload widget, query image, results grid, score chart

Streamlit reruns this entire file top-to-bottom on every interaction.
st.session_state persists data across reruns within the same browser session.
"""

import sys
from pathlib import Path

# ensure project root is on sys.path regardless of how streamlit is invoked
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import streamlit as st

from frontend.api_client import health, search
from frontend.components import (
    render_health_badge,
    render_query_image,
    render_results,
    render_score_chart,
    render_sidebar_controls,
)

# page config — must be the first Streamlit call
st.set_page_config(
    page_title="Image Similarity Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:

    # sidebar
    backend_status = health()
    render_health_badge(backend_status)
    controls = render_sidebar_controls()

    # header
    st.title("🔍 Image Similarity Search")
    st.caption(
        "Upload any image — CLIP encodes it into a 512-d vector, "
        "FAISS finds the most semantically similar images in the index."
    )
    st.divider()

    if not backend_status.reachable:
        st.error(
            "Backend is not reachable. "
            "Start the API server with `python main.py` and refresh."
        )
        st.stop()   # halt rendering — nothing else makes sense without the API

    # upload
    uploaded = st.file_uploader(
        "Upload a query image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload any image — the system finds visually similar images.",
    )

    if uploaded is None:
        st.info("Upload an image above to begin searching.")
        st.stop()

    # read bytes once — st.file_uploader returns a buffer
    image_bytes = uploaded.read()

    col_query, col_gap, col_info = st.columns([1, 0.1, 2])

    with col_query:
        render_query_image(image_bytes, uploaded.name)

    with col_info:
        st.markdown("### How it works")
        st.markdown(
            "1. Image is resized to 224×224 and normalised  \n"
            "2. CLIP ViT-B-32 encodes it to a 512-d vector  \n"
            "3. L2-normalised → cosine similarity = dot product  \n"
            "4. FAISS ANN search returns top-K nearest vectors  \n"
            "5. Integer indices resolve to image paths  \n"
        )

    st.divider()

    # search
    if st.button("🔍 Search", type="primary", use_container_width=False):
        with st.spinner("Encoding and searching..."):
            try:
                response = search(
                    image_bytes=image_bytes,
                    filename=uploaded.name,
                    k=controls["k"],
                )
                # persist results across reruns so the grid
                # doesn't disappear when the user adjusts controls
                st.session_state["last_response"] = response

            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()

    # results — render from session state if available
    if "last_response" in st.session_state:
        response = st.session_state["last_response"]

        render_results(response, cols=controls["cols"])

        if controls["show_chart"]:
            st.markdown("### Similarity score distribution")
            render_score_chart(response)


if __name__ == "__main__":
    main()