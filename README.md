# OpenDoc AI

OpenDoc AI is an evidence-aware document question-answering workspace. Upload a small collection, ask across it, and open the excerpts behind an answer. The app supports PDF, DOCX, TXT, CSV, XLSX, PNG and JPEG, with Tesseract OCR for images and image-based PDF pages.

## Problem and objectives

Document collections mix prose, tables and scans. A single retrieval strategy can miss exact terms, overrepresent one file in a comparison, or give a model plausible-looking context for a question the documents cannot answer. OpenDoc AI aims to reduce those failures and make them observable in a repeatable benchmark.

Its technical contribution is a bounded adaptive pipeline that routes by query intent, checks evidence before generation, and validates source identifiers and verbatim excerpts. The same corpus and generation backend can be used to compare semantic, hybrid and adaptive retrieval.

## Run on Windows 11

Install CPython 3.12 x64. For OCR, install Tesseract with English language data and add its install directory to PATH. The text-based sample corpus works without Tesseract.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux/macOS, use `python3.12 -m venv .venv` and `.venv/bin/python`. The supplied Linux CPU wheel targets x86-64. On Linux ARM, install the equivalent official PyTorch CPU build for your platform first. The first indexing operation downloads pinned Hugging Face model weights. Set `HF_HUB_OFFLINE=1` once the model cache is populated if you need offline startup.

Open the Streamlit URL shown in the terminal, choose **Try sample documents** and try:

- What are Aurora station's winter operating hours?
- Compare the winter desk reservation lead times at Aurora and Boreal.
- What is Aurora's satellite internet speed and when is its drinking water delivered?
- What are Boreal station's winter operating hours? Follow up with “And what about its desk reservation lead time?”
- What is the manager's email address at Aurora station?

Files are prepared automatically when attached. The app uses Groq automatically when the operator configures `GROQ_API_KEY` in the ignored `.env` or Streamlit Secrets. Without a configured provider, the app returns supporting passages. Visitors can use the app without supplying credentials. [Configuration reference](docs/configuration.md)

## System and workflow

```mermaid
flowchart LR
  U[Streamlit workbench] --> V[Validate uploads]
  V --> P[Parse or run OCR]
  P --> C[Clean and chunk with source metadata]
  C --> I[Session FAISS and BM25 indexes]
  U --> R[Question and conversation context]
  I --> R
  R --> W[Retrieval and generation]
  W --> U
  W --> E[Benchmark and metrics dashboard]
```

```mermaid
flowchart TD
  Q[Question] --> T[Route and rewrite]
  T --> S[Semantic, hybrid, balanced or decomposed retrieval]
  S --> K[Rerank and fit context budget]
  K --> G{Evidence sufficient?}
  G -->|First failure| R[Broaden search once]
  R --> K
  G -->|Second failure| A[Abstain]
  G -->|Yes| L[Generate claims and source excerpts]
  L --> C{Citations validate?}
  C -->|Yes| H[Show answer and highlighted sources]
  C -->|No| A
```

| Mode | Retrieval |
| --- | --- |
| Baseline | MiniLM cosine similarity via FAISS |
| Hybrid | Cosine and BM25 reciprocal-rank fusion with TinyBERT cross-encoder reranking |
| Adaptive | Rule-based routing, semantic conceptual search, hybrid factual search, balanced comparison, bounded decomposition and one evidence-gated retry |

Python 3.12, Streamlit and Pydantic provide the application layer. LangChain messages and ChatGroq handle hosted generation. LangGraph handles adaptive retrieval and the retry transition. PyMuPDF, python-docx, Pandas, OpenPyXL and Tesseract parse inputs. Pytest covers core behavior and Streamlit. RAGAS is an optional benchmark dependency.

## Repository map

| Path | Responsibility |
| --- | --- |
| `app.py` | Upload, chat, conversation export, evidence viewer and evaluation dashboard |
| `config/` | Validated runtime settings |
| `src/ingestion.py` | Validation, parsing, OCR, preprocessing and chunking |
| `src/retrieval.py` | FAISS, BM25, MiniLM and cross-encoder |
| `src/rag.py`, `src/generation.py` | RAG modes, routing, streaming, quotas and citation validation |
| `src/evaluation.py`, `benchmarks/` | Metrics, labeled dataset, CLI and CSV/JSON exports |
| `sample_documents/`, `tests/`, `docs/` | Corpus, automated checks and guides |

## Evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m benchmarks.run
```

The CLI scores all three architectures on the same annotated cases, exports CSV and JSON, for the standalone dashboard (`python -m streamlit run evaluation_app.py`). Offline runs use real retrieval and verbatim extraction with zero generation API calls. Install `requirements-eval.txt` and add `--ragas` to opt in to Groq judge calls. Add `--groq` to benchmark hosted generation. Hosted flags consume quota and pace rows. Judge calls can still hit the token ceiling because each metric can issue multiple calls.

Evidence labels drive Precision@5, Recall@5, MRR, ranked context precision and context recall. Reference facts drive phrase coverage. Lexical answer relevancy and excerpt integrity are reference-free. RAGAS measures faithfulness and factual correctness with an LLM judge. Latency is measured locally, provider token data is recorded when available, and the request counter measures generation calls. [Evaluation report and limitations](docs/evaluation.md)

In the included eight-question offline benchmark, all three architectures achieved 100% evidence recall at five. Adaptive answered all six answerable cases and abstained on both unsupported cases. Baseline and hybrid returned excerpts for all eight cases. These results describe the sample corpus. [CSV results](benchmarks/results/metrics.csv) · [JSON results](benchmarks/results/metrics.json)

## Security, privacy and operating limits

Documents and conversations live in the active Streamlit session. Reloading or reconnecting can lose that state. Removing documents rebuilds the index and clears the associated conversation, whose historical answers can contain copies of removed excerpts. Uploaded documents are treated as untrusted data. Generation has no tools, evidence snippets are rendered as escaped HTML, and the app never loads a user-supplied serialized index. A matching quote verifies provenance. The model can still misinterpret a quote or miss relevant context. Public instances share CPU and the configured host-key quota.

Groq receives the question, any included prior question, and selected excerpts. Offline mode keeps text extraction, retrieval and response generation on the app host. Groq Free lists GPT-OSS 20B with 30 RPM, 1,000 RPD, 8,000 TPM and 200,000 TPD as published limits. Account-specific quotas can differ. Streamlit documents a resource range of 690 MB to 2.7 GB RAM and up to 2 CPU cores, and apps may sleep. The default 8 documents, 600 chunks, compact models and bounded context help keep sessions small. [Groq limits](https://console.groq.com/docs/rate-limits) · [Streamlit Cloud resources](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)

## Deploy and troubleshoot

Deploy from a public GitHub repository to Streamlit Community Cloud using Python 3.12 and `app.py`. See the [deployment guide](docs/deployment.md) for exact settings, Docker and Hugging Face eligibility. Hugging Face requires a paid plan to create Docker Spaces as of December 2026. Streamlit Community Cloud is the zero-cost path described here.

- **OCR unavailable** — put Tesseract on PATH, restart Streamlit and check that the configured language data are installed.
- **Index initialization fails** — allow model downloads on first use and verify the target is using Python 3.12 x64. On a memory-constrained host, set `OPENDOC_RERANK=false`.
- **First indexing is slow on Windows** — imports and model initialization can take over a minute on a cold process. Later requests reuse the loaded models.
- **Groq returns 429** — allow the quota window to reset or use offline excerpts.
- **Weak non-English retrieval** — the embedding and reranking models favor English. The prompted answer language and installed OCR languages can differ from retrieval quality.

Further work includes a larger labeled corpus, calibrated evidence evaluation, multilingual routing, and load testing for concurrent sessions.

[Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [Tests](docs/testing.md) · [Project abstract and résumé entry](docs/project-summary.md) · [AGPL-3.0-only license](LICENSE)

