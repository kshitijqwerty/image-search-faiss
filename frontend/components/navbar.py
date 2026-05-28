import streamlit as st


def render_navbar(backend):
    status = "🟢 Online" if backend.reachable else "🔴 Offline"

    col1, col2 = st.columns([4, 1])

    with col1:
        st.title("🔍 Image Similarity Search")
        st.caption("CLIP + FAISS + FastAPI")

    with col2:
        st.metric("API Status", status)