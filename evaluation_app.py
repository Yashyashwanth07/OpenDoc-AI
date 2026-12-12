"""Standalone benchmark dashboard for local review."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluation import METRICS

ROOT = Path(__file__).resolve().parent


def dashboard() -> None:
    st.subheader("Architecture benchmark")
    path = ROOT / "benchmarks" / "results" / "metrics.json"
    if not path.exists():
        st.info("Run python -m benchmarks.run to generate benchmark results.")
        return
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        frame = pd.DataFrame(result["rows"])
    except (OSError, ValueError, KeyError):
        st.error("Benchmark results are unavailable.")
        return
    st.caption(f'Generator: {result["settings"]["generation"]} · top K: {result["settings"]["top_k"]}'
               f' · reranker: {"enabled" if result["settings"]["reranking"] else "disabled"}')
    available = [name for name in METRICS if name in frame and frame[name].notna().any()]
    if not available:
        st.info("No measured values in this run.")
        return
    means = frame.groupby("architecture")[available].mean()
    metric = st.selectbox("Metric", available, format_func=lambda x: x.replace("_", " "))
    st.caption(METRICS[metric])
    st.bar_chart(means[metric].dropna())
    st.dataframe(means)
    with st.expander("Per-question results"):
        st.dataframe(frame)
    st.download_button("Download benchmark CSV", frame.to_csv(index=False), "benchmark.csv")


if __name__ == "__main__":
    st.set_page_config(page_title="OpenDoc AI Evaluation", layout="wide")
    dashboard()
