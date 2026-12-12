# Architecture

Streamlit orchestrates the app. Its session state owns one list of parsed documents, one in-memory index, and at most 30 conversation turns. A batch is prepared before index replacement. Duplicate bytes share a document identity. Removing a document rebuilds from remaining chunks, then clears conversation references. Shared resources contain only model weights and the host request limiter. No user text is put in a shared cache. CPU model calls are synchronized to avoid stacking inference memory across sessions.

## Ingestion and retrieval

Extensions select the parser. Container types are checked against expected signatures or package entries, and UTF-8 text and CSV use bounded parsing. PDF is split by page, DOCX by heading, TXT by Markdown heading, CSV by row, and XLSX by sheet and row. Within each unit the splitter prefers line and sentence boundaries with bounded overlap. PDFs preserve physical page numbers. A scan-heavy PDF is capped at ten OCR pages. Native Office formulas are read as cached values. Macros and external workbook links are never evaluated.

FAISS stores normalized MiniLM vectors with exact inner-product search. BM25 works over Unicode word tokens and keeps terms containing dots or hyphens. Reciprocal-rank fusion combines the rankings. The cross-encoder reranks a small candidate set. For comparisons the system searches per document and merges ranked candidates round-robin. Decomposed queries search up to three subquestions and merge candidates before context selection. Follow-ups prepend the previous question to give a short antecedent.

## Evidence and generation

Adaptive retrieval applies overlap and cosine thresholds with a separate comparison coverage check and a lexical coverage heuristic for decomposed steps. If the evidence gate rejects the first attempt, LangGraph runs one broader search. These signals are heuristics. For evidence that passes, generation receives a bounded JSON bundle with five or fewer chunks and untrusted source metadata. LangChain streams provider output as JSON. The UI previews complete claims after source and quote validation and replaces the preview with the final validated result. Invalid citations or malformed final JSON trigger abstention. Local Ollama returns a complete response due to the local adapter's request format.

Abstention reduces irrelevant outputs but misses some unsupported questions. Validated citations establish that a quote exists in context. Claim entailment remains a model and evaluation concern. Upload checks bound common resource abuse and the service still uses native document parsers. Deploy the app as a public demo for small documents.

## Operational bounds

Session quotas use a sliding one-minute window and a lifetime request count. The host-key limiter is process-local. Groq returns its own provider-side quota errors, including token limits. Provider calls have timeouts and zero SDK retries. Retrieval retries are bounded independently by the graph. Session reload may reset local counters, while the host key's limiter continues for the process lifetime. Production multi-replica deployment would require an external shared limiter and stronger tenant controls.

