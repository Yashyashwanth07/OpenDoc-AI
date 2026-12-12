# Testing

Install `requirements-dev.txt` and run `python -m pytest -q`. CI uses CPython 3.12 on Windows and Linux and checks installed dependency constraints with `python -m pip check`.

OpenDoc defaults to the portable FAISS loader on Windows to avoid AVX2 DLL initialization failures seen during local verification. A caller can override it with the FAISS environment setting.

Tests use a deterministic local encoder, in-memory test files and a fake LangChain-compatible stream. They cover routing, comparison, abstention, each RAG architecture, production index construction, Office/PDF/CSV inputs, invalid uploads, mocked OCR, citation validation, rate limits and the Streamlit sample chat. The Groq client constructor test uses a placeholder key and makes no requests.

Run `python -m benchmarks.run` to exercise the actual MiniLM and TinyBERT checkpoints and export measurements. With Tesseract installed, verify OCR by uploading a photo of a high-contrast typed page. In a deployed app, test an isolated second browser session, remove a document from the first session, and verify that both the evidence list and conversation reset after the rebuild. Validate hosted inference with a Groq Free key and monitor its quota dashboard.

