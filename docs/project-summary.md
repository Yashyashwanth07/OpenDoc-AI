# Project abstract

OpenDoc AI is an interactive retrieval-augmented question-answering system for mixed-format document collections. It applies lexical and semantic retrieval, cross-encoder reranking, and a bounded adaptive policy for factual, conceptual, comparison, multi-part and follow-up questions. It gates model calls on evidence quality, validates verbatim citations and displays each source in context. A reproducible benchmark compares three retrieval architectures using annotated sample documents and reports quality, reliability and latency measurements. The deployment uses CPU-compatible local retrieval and optional hosted inference.

## Résumé entry

Built OpenDoc AI, an evidence-aware document QA application using Python, Streamlit, LangChain and LangGraph. Implemented multi-format ingestion with OCR, FAISS and BM25 hybrid retrieval, TinyBERT reranking, conversation-aware routing, evidence-gated abstention and streamed, source-validated answers. Added a reproducible benchmark across three retrieval architectures and Windows/Linux CI with mocked inference tests.

