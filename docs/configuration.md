# API and configuration

The app exposes a Streamlit UI. Its Python API can be imported from the repository root.

```python
from config.settings import Settings
from src.generation import Extractive
from src.ingestion import ingest
from src.rag import RAG
from src.retrieval import Index, MiniLM, TinyBERT

cfg = Settings()
chunks = ingest("manual.txt", b"Aurora requires 48 hours of notice.", cfg)
rag = RAG(Index(chunks, MiniLM()), cfg, TinyBERT())
answer = rag.ask("How much notice does Aurora require?", Extractive(), "adaptive")
print(answer.text)
```

`ingest` raises `InputError` with a safe message. `RAG.ask` accepts optional earlier questions and a completed-claim callback. The answer exposes the final claims, retrieval set, strategy, attempts, timing and usage. Model failures raise `ServiceError`. Inject an encoder, reranker and generator for tests.

Runtime options are read from `.env` or environment variables under `OPENDOC_`. The Groq key can also be a Streamlit secret. A user-supplied key takes precedence for that session.

| Setting | Default and use |
| --- | --- |
| `GROQ_API_KEY` | Optional backend secret |
| `OPENDOC_MODEL` | `openai/gpt-oss-20b`; custom models must support JSON chat output |
| `OPENDOC_UPLOAD_MB` | 10 MiB app limit; increase Streamlit server.maxUploadSize separately |
| `OPENDOC_MAX_DOCUMENTS`, `OPENDOC_MAX_CHUNKS` | 8, 600 per session |
| `OPENDOC_MAX_BLOCKS` | 300 pages or structure units per upload |
| `OPENDOC_CONTEXT_CHARS` | 4,800 characters, including a metadata allowance; tokenization varies by language |
| `OPENDOC_MAX_OUTPUT_TOKENS` | 1,500 generation tokens per model call |
| `OPENDOC_REQUESTS_PER_MINUTE`, `OPENDOC_REQUESTS_PER_SESSION` | 5 and 35 |
| `OPENDOC_SHARED_REQUESTS_PER_MINUTE` | 6 per app process for the host key |
| `OPENDOC_TIMEOUT` | 30 seconds per provider request |
| `OPENDOC_OCR_LANGUAGES` | `eng`; install all requested Tesseract language packs |
| `OPENDOC_RERANK` | `true`; disable to lower CPU and memory usage |
| `OPENDOC_SOURCE_URL` | Public source link shown in the app |
| `OPENDOC_LOCAL_URL`, `OPENDOC_LOCAL_MODEL` | Blank endpoint, `qwen2.5:1.5b` model |

For local inference, install Ollama, pull the model with `ollama pull qwen2.5:1.5b` and set `OPENDOC_LOCAL_URL=http://127.0.0.1:11434`. Keep this server-side setting pointed at a trusted instance. Response length is capped at 1,500 generation tokens. Use offline excerpts to run without an inference server.

