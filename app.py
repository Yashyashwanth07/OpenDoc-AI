"""Streamlit entry point for OpenDoc AI."""
from hashlib import sha256
import json
import logging
import os
from pathlib import Path

import streamlit as st

from config.settings import settings
from src.generation import ABSTAIN, Extractive, Quota, ServiceError, groq_generator, local_generator
from src.ingestion import Chunk, InputError, SUPPORTED, ingest
from src.rag import RAG
from src.retrieval import Index, MiniLM, TinyBERT

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("opendoc")
st.set_page_config(page_title="OpenDoc AI", page_icon="📑", layout="centered", initial_sidebar_state="auto")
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
        raise InputError("This conversation has reached its document limit.")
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
                    raise InputError("Remove a document before adding another.")
                if sum(map(len, candidate)) + len(doc) > CFG.max_chunks:
                    raise InputError("These documents are too large to use together.")
                candidate.append(doc)
                ids.add(doc[0].document)
        except InputError as exc:
            failures.append((name[:100], str(exc)))
        progress.progress(i / len(files), text=f"Read {i} of {len(files)} files")
    try:
        if len(candidate) != len(st.session_state.documents):
            with st.spinner("Preparing your documents"):
                replace_documents(candidate)
            LOG.info("index_updated documents=%d chunks=%d", len(candidate), sum(map(len, candidate)))
            st.success(f"{len(candidate)} documents ready")
    except Exception as exc:
        LOG.warning("index_failed error_type=%s", type(exc).__name__)
        st.error("Documents could not be prepared. Remove and reattach the files to try again.")
    finally:
        progress.empty()
    for name, message in failures:
        st.warning(message)
        st.text(name)


def answer_view(turn: dict) -> None:
    # Plain text prevents Markdown links, HTML and remote images in model output.
    st.text(turn["answer"])
    cited = {claim["source"] for claim in turn["claims"]}
    if cited:
        with st.expander("Sources"):
            for i, hit in enumerate(turn["hits"], 1):
                if i not in cited:
                    continue
                location = " · ".join(str(v) for v in (
                    hit["filename"], f'Page {hit["page"]}' if hit["page"] else "", hit["section"]
                ) if v)
                quotes = [c["quote"] for c in turn["claims"] if c["source"] == i]
                st.text(f'[{i}] {location}')
                text = hit["text"]
                import re

                patterns = sorted(set(quotes), key=len, reverse=True)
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


def sync_uploads(uploads) -> None:
    """Process new attachments once, even when the chat reruns."""
    state = st.session_state
    previous = state.get("upload_selection", set())
    current, pending = set(), []
    for file in uploads:
        identity = (file.name, sha256(file.getbuffer()).digest())
        if identity not in previous and identity not in current:
            pending.append((file.name, file.getvalue()))
        current.add(identity)
    state.upload_selection = current
    if pending:
        handle_batch(pending)


def main() -> None:
    state = st.session_state
    if "documents" not in state:
        state.documents, state.history, state.index = [], [], None
        state.quota = Quota(CFG.requests_per_minute, CFG.requests_per_session)

    st.html(ROOT / "assets" / "chat.css")
    key = os.getenv("GROQ_API_KEY") or SECRETS.get("GROQ_API_KEY", "")
    with st.sidebar:
        st.header("OpenDoc AI")
        if st.button("New conversation", width="stretch"):
            state.history = []
            st.rerun()

        st.subheader("Documents")
        uploads = st.file_uploader(
            "Attach documents", type=SUPPORTED, accept_multiple_files=True,
            help=f"{CFG.upload_mb} MB per file",
        )
        sync_uploads(uploads)
        if st.button("Try sample documents", width="stretch"):
            files = sorted((ROOT / "sample_documents").iterdir())
            handle_batch([(path.name, path.read_bytes()) for path in files
                          if path.suffix in {".txt", ".csv"}])
        for document in state.documents:
            name, remove = st.columns([5, 2], vertical_alignment="center")
            name.text(document[0].filename)
            if remove.button("Remove", key=f"remove_{document[0].document}"):
                try:
                    replace_documents([doc for doc in state.documents if doc is not document])
                    state.history = []
                    st.rerun()
                except Exception as exc:
                    LOG.warning("removal_failed error_type=%s", type(exc).__name__)
                    st.error("The document could not be removed. Please try again.")
        if state.history:
            transcript = [{"question": turn["question"], "answer": turn["answer"]}
                          for turn in state.history]
            st.download_button("Download conversation", json.dumps(transcript, ensure_ascii=False, indent=2),
                               "opendoc-conversation.json", mime="application/json", width="stretch")
        if key:
            st.caption("Questions and relevant excerpts are sent to Groq to generate answers.")
        else:
            st.caption("Documents are available for the duration of this session.")

    if not state.history:
        with st.container(key="welcome"):
            st.title("OpenDoc AI")
            st.markdown("### What would you like to know?")
            st.write("Attach documents from the sidebar, then ask a question.")
    for turn in state.history:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            answer_view(turn)
    question = st.chat_input("Ask about your documents", max_chars=1000, disabled=state.index is None)
    if not question or not question.strip():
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
            if key:
                generator = groq_generator(CFG, key, state.quota,
                                           shared_quota(CFG.shared_requests_per_minute))
            elif CFG.local_url:
                generator = local_generator(CFG, state.quota)
            rag = RAG(state.index, CFG, TinyBERT() if CFG.rerank else None)
            with st.spinner("Reading your documents"):
                answer = rag.ask(question, generator, "adaptive",
                                 [turn["question"] for turn in state.history[-3:]], emit)
        except ServiceError:
            preview.empty()
            st.warning("Answers are temporarily unavailable. Please try again later.")
            return
        except Exception as exc:
            preview.empty()
            LOG.warning("answer_failed error_type=%s", type(exc).__name__)
            st.error("OpenDoc could not answer right now. Please try again.")
            return
        preview.empty()
        turn = {"question": question, "answer": (answer.text if answer.text != ABSTAIN else
                           "I couldn’t find an answer in your documents. Try a more specific question."),
                "hits": [hit.chunk.model_dump() for hit in answer.hits],
                "claims": [claim.model_dump() for claim in answer.claims]}
        state.history = [*state.history[-29:], turn]
        answer_view(turn)


if __name__ == "__main__":
    main()

