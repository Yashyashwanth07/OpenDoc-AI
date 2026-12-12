"""Compare the same corpus and generator across retrieval architectures."""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sysconfig
from time import perf_counter, sleep

from config.settings import settings
from src.evaluation import metrics, ragas_scores
from src.generation import Extractive, Quota, ServiceError, groq_generator
from src.ingestion import ingest
from src.rag import RAG
from src.retrieval import Index, MiniLM, TinyBERT

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results")
    parser.add_argument("--groq", action="store_true", help="Use hosted generation")
    parser.add_argument("--ragas", action="store_true", help="Opt in to hosted judge requests")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--seconds-between-cases", type=float, default=15,
                        help="Minimum delay between hosted evaluations")
    args = parser.parse_args()
    cfg = settings()
    if args.seconds_between_cases < 0:
        parser.error("The pacing interval must be non-negative.")
    key = os.getenv("GROQ_API_KEY")
    if (args.groq or args.ragas) and not key:
        parser.error("Set GROQ_API_KEY for hosted benchmark options.")
    corpus = [
        chunk for path in sorted((ROOT / "sample_documents").iterdir())
        if path.suffix in {".txt", ".csv"}
        for chunk in ingest(path.name, path.read_bytes(), cfg)
    ]
    encoder = MiniLM()
    index = Index(corpus, encoder)
    reranker = None if args.no_rerank else TinyBERT()
    if reranker:
        reranker.score("warmup", [corpus[0].text])
    rag = RAG(index, cfg, reranker)
    generator = (groq_generator(cfg, key, Quota(cfg.requests_per_minute, cfg.requests_per_session))
                 if args.groq else Extractive())
    cases = json.loads((ROOT / "benchmarks" / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        for mode in ("baseline", "hybrid", "adaptive"):
            if rows and (args.groq or args.ragas):
                sleep(max(args.seconds_between_cases, 60 / cfg.requests_per_minute + 0.1))
            start = perf_counter()
            try:
                answer = rag.ask(case["question"], generator, mode, case.get("previous"))
            except ServiceError as exc:
                parser.exit(1, f"Benchmark stopped: {exc}\n")
            elapsed = (perf_counter() - start) * 1000
            row = {"case": case["id"], "architecture": mode, "strategy": answer.strategy,
                   "attempts": answer.attempts, "answer": answer.text,
                   "end_to_end_ms": elapsed, **metrics(answer, case, encoder=encoder),
                   "judge_status": "disabled"}
            if args.ragas:
                try:
                    row.update(asyncio.run(ragas_scores(answer, case, key, cfg.model)))
                    row["judge_status"] = "scored" if answer.claims else "abstained"
                except Exception as exc:
                    row["judge_status"] = f"unavailable ({type(exc).__name__})"
            rows.append({k: None if isinstance(v, float) and not math.isfinite(v) else v
                         for k, v in row.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "metrics.json").write_text(json.dumps({
        "settings": {"generation": cfg.model if args.groq else "offline extractive",
                     "reranking": bool(reranker), "top_k": 5, "ragas": args.ragas,
                     "run_utc": datetime.now(timezone.utc).isoformat(),
                     "platform": sysconfig.get_platform(),
                     "python": platform.python_version(),
                     "packages": {name: version(name) for name in (
                         "torch", "sentence-transformers", "transformers", "faiss-cpu",
                     )}},
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
