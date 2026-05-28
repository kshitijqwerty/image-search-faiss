import io
import streamlit as st
from PIL import Image


def render_sidebar():
    with st.sidebar:

        st.markdown("### Upload")

        uploaded = st.file_uploader(
            "Query Image",
            type=["jpg", "jpeg", "png"],
            max_upload_size=10
        )

        image_bytes = None

        if uploaded:
            image_bytes = uploaded.getvalue()

            st.image(
                Image.open(io.BytesIO(image_bytes)),
            )

        st.markdown("---")

        st.markdown("### Search Options")

        k = st.slider(
            "Top K",
            min_value=1,
            max_value=20,
            value=10
        )

        min_score = st.slider(
            "Minimum Score",
            0.0,
            1.0,
            0.0
        )

        search_btn = st.button(
            "Search",
            use_container_width=True
        )

        return {
            "uploaded": uploaded,
            "image_bytes": image_bytes,
            "k": k,
            "min_score": min_score,
            "search_clicked": search_btn,
        }