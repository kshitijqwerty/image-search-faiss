import io
import requests
import streamlit as st
from PIL import Image

from frontend.api_client import image_url


def fetch_image(image_id: int):
    try:
        r = requests.get(
            image_url(image_id),
            timeout=5
        )

        if r.status_code == 200:
            return Image.open(io.BytesIO(r.content))

    except Exception:
        return None


def render_results(results):

    cols_per_row = 4

    for i in range(0, len(results), cols_per_row):

        cols = st.columns(cols_per_row)

        for col, result in zip(cols, results[i:i+cols_per_row]):

            with col:

                img = fetch_image(result.image_id)

                if img:
                    st.image(img, use_container_width=True)

                st.markdown(
                    f"""
                    <div class="image-card">
                        <div class="image-meta">
                            <div><b>ID:</b> {result.image_id}</div>
                            <div><b>Label:</b> {result.label}</div>
                            <div class="score">
                                Score: {result.score:.4f}
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )