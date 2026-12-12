# Evaluation report

## Included offline run

The bundled Windows x64 run used CPython 3.12.10, the pinned MiniLM and TinyBERT checkpoints, and the offline extractive backend. It evaluated eight cases per architecture. Latency includes retrieval and extraction on a warmed model.

| Architecture | Precision@5 | Recall@5 | MRR | Abstention accuracy | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 26.7% | 100% | 1.000 | 75% | 37.8 ms |
| Hybrid | 26.7% | 100% | 0.917 | 75% | 74.4 ms |
| Adaptive | 26.7% | 100% | 1.000 | 100% | 106.7 ms |

Adaptive answered the six answerable cases and abstained twice. Its mean unsupported-claim proxy was 50.0%, compared with 66.7% for baseline and hybrid, largely because offline mode can include extra verbatim excerpts even when the answer is present. All three covered the expected reference phrases. Hosted generation and RAGAS judge metrics were unavailable in this run. [Per-case CSV](../benchmarks/results/metrics.csv) · [JSON with run metadata](../benchmarks/results/metrics.json)

## Run record template

Record the date, commit, host CPU and RAM, dependency versions, model checkpoints, generation backend, whether reranking was enabled, corpus revision and any judge failures. Report per-mode aggregate metrics and the number of scored cases. Attach the raw CSV and JSON and discuss failure cases and variance before making claims about differences.

## Dataset and metric interpretation

The benchmark uses two fictional field-station notes and a transit CSV. Eight labeled questions cover factual, conceptual, comparative, decomposed, contextual, tabular and unsupported cases. Labels identify a filename and a verbatim supporting excerpt. Evaluation matches labels to retrieved chunks and compares generated answers to reference fact phrases. The corpus is deliberately small and English-language.

| Family | Measures |
| --- | --- |
| Retrieval | Precision@5 divides by five, recall counts covered gold excerpts, and MRR uses the first relevant rank. Mean cosine describes retrieved candidates. |
| Context | Context precision averages precision at relevant ranks, and recall measures annotated excerpt coverage. |
| Generation | Lexical relevancy measures overlap with question terms. Fact coverage checks phrases from the answer key. RAGAS faithfulness and factual correctness require a Groq judge. |
| Reliability | Citation accuracy checks verbatim excerpt integrity. Unsupported claim rate counts claims whose cited chunk misses all gold excerpts. Abstention accuracy compares output presence with annotated answerability. |
| Performance | End-to-end, retrieval and generation milliseconds, provider tokens when available and generation request count. Judging overhead is excluded. |

The unsupported-claim proxy measures citation agreement with the annotated evidence. A chunk can contain relevant text while failing to entail the claim. Citation accuracy is conditioned on emitted claims, so review it with abstention and answer coverage. Null values mark unavailable or inapplicable scores. The dashboard averages available values by architecture. Inspect the per-case rows before comparing aggregate scores.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m benchmarks.run --groq --ragas --output benchmarks/hosted-results
```

The standalone dashboard (`python -m streamlit run evaluation_app.py`) reads `benchmarks/results/metrics.json`. Enable hosted judging only when you want to send the benchmark cases and chosen evidence to Groq. Scores are sensitive to prompt, judge capabilities and the small reference set. Judge request failures are recorded per row.

