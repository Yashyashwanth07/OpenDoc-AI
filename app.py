"""Streamlit entry point for OpenDoc AI."""
import json
import logging
import os
from pathlib import Path
import shutil

import pandas as pd
import streamlit as st

from config.settings import settings
from src.evaluation import METRICS
from src.generation import Extractive, Quota, ServiceError, groq_generator, local_generator
from src.ingestion import Chunk, InputError, SUPPORTED, ingest
from src.rag import RAG
from src.retrieval import Index, MiniLM, TinyBERT, terms

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("opendoc")
st.set_page_config(page_title="OpenDoc AI", page_icon="📑", layout="wide")
try:
    SECRETS = st.secrets.to_dict()
except FileNotFoundError:
    SECRETS = {}
CFG = settings(SECRETS)


@st.cache_resource
def shared_quota(rate: int) -> Quota:
    return Quota(rate)


def replace_documents(documents: list[list[Chunk]]) -> None:
    chunks = [chunk for document in documents for chunk in document]
    if len(documents) > CFG.max_documents or len(chunks) > CFG.max_chunks:
        raise InputError("Session document or chunk limit exceeded.")
    index = Index(chunks, MiniLM()) if chunks else None
    st.session_state.documents = documents
    st.session_state.index = index


def handle_batch(files) -> None:
    candidate = list(st.session_state.documents)
    ids = {doc[0].document for doc in candidate}
    progress = st.progress(0, text="Reading documents")
    failures = []
    for i, (name, data) in enumerate(files, 1):
        try:
            doc = ingest(name, data, CFG)
            if doc[0].document not in ids:
                if len(candidate) == CFG.max_documents:
                    raise InputError("Session document limit reached.")
                if sum(map(len, candidate)) + len(doc) > CFG.max_chunks:
                    raise InputError("Session chunk limit reached.")
                candidate.append(doc)
                ids.add(doc[0].document)
        except InputError as exc:
            failures.append((name[:100], str(exc)))
        progress.progress(i / len(files), text=f"Read {i} of {len(files)} files")
    try:
        if len(candidate) != len(st.session_state.documents):
            with st.spinner("Updating the search index"):
                replace_documents(candidate)
            LOG.info("index_updated documents=%d chunks=%d", len(candidate), sum(map(len, candidate)))
            st.success(f"{len(candidate)} indexed documents")
    except Exception as exc:
        LOG.warning("index_failed error_type=%s", type(exc).__name__)
        st.error("The search index could not be built. Check that model files are available.")
    finally:
        progress.empty()
    for name, message in failures:
        st.warning(message)
        st.text(name)


def answer_view(turn: dict) -> None:
    # Plain text prevents Markdown links, HTML and remote images in model output.
    st.text(turn["answer"])
    st.caption(turn["details"])
    if turn["hits"]:
        with st.expander("Sources and retrieved evidence"):
            for i, hit in enumerate(turn["hits"], 1):
                location = " · ".join(str(v) for v in (
                    hit["filename"], f'Page {hit["page"]}' if hit["page"] else "", hit["section"]
                ) if v)
                quotes = [c["quote"] for c in turn["claims"] if c["source"] == i]
                st.text(f'[{i}] {location} · {"cited" if quotes else "retrieved"}')
                text = hit["text"]
                import re

                patterns = sorted(set(quotes), key=len, reverse=True)
                if not patterns:
                    patterns = sorted(set(terms(turn["question"])), key=len, reverse=True)[:20]
                if patterns:
                    pieces = re.split("(" + "|".join(map(re.escape, patterns)) + ")", text, flags=re.I)
                    st.html("<div>" + "".join(
                        f"<mark>{escape(part)}</mark>" if i % 2 else escape(part)
                        for i, part in enumerate(pieces)
                    ) + "</div>")
                else:
                    st.text(text)


def escape(value: str) -> str:
    from html import escape as html_escape

    # Entire evidence is an HTML block below, with no Markdown link interpretation.
    return html_escape(value).replace("\n", "<br>").replace(":", "&#58;")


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


def main() -> None:
    state = st.session_state
    if "documents" not in state:
        state.documents, state.history, state.index = [], [], None
        state.quota = Quota(CFG.requests_per_minute, CFG.requests_per_session)

    st.title("OpenDoc AI")
    st.caption("Ask across your documents and inspect the evidence behind each answer.")
    if CFG.source_url.startswith("https://"):
        st.link_button("Source code", CFG.source_url)
    key = os.getenv("GROQ_API_KEY") or SECRETS.get("GROQ_API_KEY", "")
    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader(
            "Upload documents", type=SUPPORTED, accept_multiple_files=True,
            help=f"{CFG.upload_mb} MB per file · PDF, DOCX, TXT, CSV, XLSX and images",
        )
        if st.button("Index selected files", disabled=not uploads):
            if len(uploads) > CFG.max_documents:
                st.warning(f"Select up to {CFG.max_documents} files at a time.")
            else:
                handle_batch([(file.name, file.getvalue()) for file in uploads])
        if st.button("Load sample documents"):
            files = sorted((ROOT / "sample_documents").iterdir())
            handle_batch([(path.name, path.read_bytes()) for path in files if path.suffix in {".txt", ".csv"}])
        if state.documents:
            names = {doc[0].document: doc[0].filename for doc in state.documents}
            selected = st.multiselect("Select documents to remove", list(names), format_func=names.get)
            if st.button("Remove and rebuild", disabled=not selected):
                try:
                    replace_documents([doc for doc in state.documents if doc[0].document not in selected])
                    # Historical turns contain copies of the removed excerpts.
                    state.history = []
                    st.rerun()
                except Exception as exc:
                    LOG.warning("rebuild_failed error_type=%s", type(exc).__name__)
                    st.error("The index could not be rebuilt. Your previous index is still available.")
        st.caption(f"{len(state.documents)}/{CFG.max_documents} documents · "
                   f"{sum(map(len, state.documents))}/{CFG.max_chunks} chunks")
        st.header("Inference")
        own_key = st.text_input("Your Groq API key (optional)", type="password", max_chars=256)
        modes = ["Groq", "Offline excerpts"] if own_key or key else ["Offline excerpts", "Groq"]
        if CFG.local_url:
            modes.append("Local Ollama")
        provider = st.selectbox("Provider", modes)
        mode = st.selectbox("Retrieval", ["adaptive", "hybrid", "baseline"], format_func=str.title)
        if provider == "Groq":
            st.caption("Groq receives questions, relevant history and selected excerpts. "
                       "Use only documents you can share with Groq.")
            if not (own_key or key):
                st.warning("Set a Groq key or select offline excerpts.")
            remaining = max(0, CFG.requests_per_session - state.quota.total)
            st.caption(f"{remaining} session requests left. Provider quota is shared for the host key.")
            if remaining <= 3:
                st.warning("Session inference quota is low.")
        else:
            st.caption("Documents and conversation are held in this app session.")
        st.caption(f'OCR engine: {"available" if shutil.which("tesseract") else "unavailable"}')
        if st.button("Clear conversation", disabled=not state.history):
            state.history = []
            st.rerun()
        st.download_button("Export conversation", json.dumps(state.history, ensure_ascii=False, indent=2),
                           "opendoc-conversation.json", mime="application/json",
                           disabled=not state.history)

    page = st.radio("View", ["Chat", "Evaluation"], horizontal=True, label_visibility="collapsed")
    if page == "Evaluation":
        dashboard()
        return
    if not state.index:
        st.info("Upload documents or load the sample field-station files to start.")
    for turn in state.history:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            answer_view(turn)
    question = st.chat_input("Ask about your documents", max_chars=1000, disabled=state.index is None)
    if not question or not question.strip():
        return
    if provider == "Groq" and not (own_key or key):
        st.warning("Groq requires an API key. Offline excerpts are available.")
        return
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        preview = st.empty()
        validated_text = []

        def emit(claim):
            validated_text.append(f"{claim.text} [{claim.source}]")
            preview.text("\n\n".join(validated_text))

        try:
            generator = Extractive()
            if provider == "Groq":
                generator = groq_generator(CFG, own_key or key, state.quota,
                                           None if own_key else shared_quota(CFG.shared_requests_per_minute))
            elif provider == "Local Ollama":
                generator = local_generator(CFG, state.quota)
            rag = RAG(state.index, CFG, TinyBERT() if CFG.rerank else None)
            with st.spinner("Searching and validating evidence"):
                answer = rag.ask(question, generator, mode,
                                 [turn["question"] for turn in state.history[-3:]], emit)
        except ServiceError as exc:
            preview.empty()
            st.warning(str(exc))
            return
        except Exception as exc:
            preview.empty()
            LOG.warning("answer_failed error_type=%s", type(exc).__name__)
            st.error("OpenDoc could not answer right now. Check local model availability and try again.")
            return
        preview.empty()
        turn = {"question": question, "answer": answer.text,
                "details": f"{answer.strategy} · {answer.attempts} retrieval pass(es) · "
                           f"{answer.retrieval_ms + answer.generation_ms:.0f} ms",
                "hits": [hit.chunk.model_dump() for hit in answer.hits],
                "claims": [claim.model_dump() for claim in answer.claims]}
        state.history = [*state.history[-29:], turn]
        answer_view(turn)


if __name__ == "__main__":
    main()

