import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))

import streamlit as st

from frontend.api_client import health, search

from frontend.components.navbar import render_navbar
from frontend.components.sidebar import render_sidebar
from frontend.components.image_grid import render_results
from frontend.components.metrics import render_metrics
from frontend.components.charts import render_score_distribution

from frontend.utils.helpers import load_css


st.set_page_config(
    page_title="Image Search",
    layout="wide"
)

load_css()

backend = health()

render_navbar(backend)

sidebar = render_sidebar()

if sidebar["search_clicked"]:

    if not sidebar["uploaded"]:
        st.warning("Upload an image.")
        st.stop()

    with st.spinner("Searching..."):

        response = search(
            image_bytes=sidebar["image_bytes"],
            filename=sidebar["uploaded"].name,
            k=sidebar["k"],
            min_score=sidebar["min_score"],
        )

        st.session_state["response"] = response

if "response" not in st.session_state:

    st.info("Upload an image and run similarity search.")
    st.stop()

response = st.session_state["response"]



render_metrics(response, backend)

st.subheader("Search Results")

st.markdown("### Similar Images")

render_results(response.results)

scores = [r.score for r in response.results]

st.markdown("### Score Distribution")

render_score_distribution(scores)