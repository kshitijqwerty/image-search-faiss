import streamlit as st
import requests


@st.cache_data(ttl=5)
def get_metrics():

    try:
        response = requests.get(
            "http://localhost:8000/api/v1/metrics",
            timeout=3
        )

        if response.status_code == 200:
            return response.json()

    except Exception:
        return None

    return None


def render_metrics(response, backend):

    metrics = get_metrics()

    # fallback values
    total_requests = "—"
    avg_latency = "—"
    cache_hit_rate = "—"
    error_rate = "—"

    if metrics:

        total_requests = metrics.get(
            "requests_total",
            "—"
        )

        avg_latency = (
            f"{metrics.get('avg_latency_ms', 0):.1f} ms"
        )

        error_rate = (
            f"{metrics.get('error_rate', 0) * 100:.2f}%"
        )

        cache_stats = metrics.get(
            "cache_stats",
            {}
        )

        hit_rate = cache_stats.get(
            "hit_rate",
            0
        )

        hits = cache_stats.get(
            "hits",
            0
        )

        misses = cache_stats.get(
            "misses",
            0
        )

        cache_hit_rate = (
            f"{hit_rate * 100:.1f}% "
            f"({hits}/{hits + misses})"
        )

    st.markdown("### System Metrics")

    cols = st.columns(6)

    cols[0].metric(
        "Query Latency",
        f"{response.query_time_ms:.1f} ms"
    )

    cols[1].metric(
        "Results",
        len(response.results)
    )

    cols[2].metric(
        "Index Size",
        f"{backend.index_size:,}"
    )

    cols[3].metric(
        "Total Requests",
        total_requests
    )

    cols[4].metric(
        "Cache Hit Rate",
        cache_hit_rate
    )

    cols[5].metric(
        "Error Rate",
        error_rate
    )