"""Transparent benchmark metrics and optional RAGAS judging."""
import re

import numpy as np

from src.generation import validate
from src.rag import Answer
from src.retrieval import Encoder, terms

METRICS = {
    "precision_at_k": "Reference evidence",
    "recall_at_k": "Reference evidence",
    "mrr": "Reference evidence",
    "context_precision": "Reference evidence · ranked",
    "context_recall": "Reference evidence coverage",
    "retrieval_similarity": "Reference-free · mean cosine",
    "answer_relevancy_proxy": "Reference-free · lexical overlap",
    "answer_question_cosine": "Reference-free · MiniLM similarity",
    "reference_fact_coverage": "Reference answer · phrase coverage",
    "citation_accuracy": "Reference-free · excerpt integrity",
    "unsupported_claim_rate": "Reference evidence · citation proxy",
    "abstention_accuracy": "Reference answerability",
    "ragas_faithfulness": "LLM as judge",
    "ragas_answer_correctness": "LLM as judge · factual correctness",
    "end_to_end_ms": "Measured · milliseconds",
    "retrieval_ms": "Measured · milliseconds",
    "generation_ms": "Measured · milliseconds",
    "token_usage": "Provider-reported",
    "api_requests": "Generation requests only",
}


def metrics(answer: Answer, case: dict, k: int = 5, encoder: Encoder | None = None) -> dict:
    evidence = case["evidence"]
    hits = answer.hits[:k]
    matches = [
        {i for i, (file, excerpt) in enumerate(evidence)
         if hit.chunk.filename == file and excerpt.casefold() in hit.chunk.text.casefold()}
        for hit in hits
    ]
    ranks = [i for i, match in enumerate(matches, 1) if match]
    seen = set().union(*matches)
    text = " ".join(claim.text for claim in answer.claims).casefold()
    query = set(terms(case["question"]))
    valid = [validate(claim, list(answer.hits)) for claim in answer.claims]
    unsupported = sum(
        not any(answer.hits[claim.source - 1].chunk.filename == file
                and excerpt.casefold() in answer.hits[claim.source - 1].chunk.text.casefold()
                for file, excerpt in evidence)
        for claim in answer.claims
    )
    cosine = None
    if text and encoder is not None:
        question_vector, response_vector = encoder.encode([case["question"], text])
        norm = np.linalg.norm(question_vector) * np.linalg.norm(response_vector)
        if norm:
            cosine = float(np.dot(question_vector, response_vector) / norm)
    return {
        "precision_at_k": len(ranks) / k if evidence else None,
        "recall_at_k": len(seen) / len(evidence) if evidence else None,
        "mrr": 1 / ranks[0] if ranks else (0 if evidence else None),
        "context_precision": sum(found / rank for found, rank in enumerate(ranks, 1))
        / len(ranks) if ranks else (0 if evidence else None),
        "context_recall": len(seen) / len(evidence) if evidence else None,
        "retrieval_similarity": sum(hit.similarity for hit in hits) / len(hits) if hits else None,
        "answer_relevancy_proxy": len(query & set(terms(text))) / len(query) if query and text else None,
        "answer_question_cosine": cosine,
        "reference_fact_coverage": sum(
            bool(re.search(r"(?<!\w)" + re.escape(fact.casefold()) + r"(?!\w)", text))
            for fact in case["facts"]
        ) / len(case["facts"]) if case["facts"] else None,
        "citation_accuracy": sum(valid) / len(valid) if valid else None,
        "unsupported_claim_rate": unsupported / len(valid) if valid else None,
        "abstention_accuracy": int(bool(answer.claims) == bool(case["answer"])),
        "ragas_faithfulness": None,
        "ragas_answer_correctness": None,
        "retrieval_ms": answer.retrieval_ms,
        "generation_ms": answer.generation_ms,
        "token_usage": answer.tokens,
        "api_requests": answer.requests,
    }


async def ragas_scores(answer: Answer, case: dict, key: str, model: str) -> dict:
    """Use Groq's OpenAI-compatible endpoint only on explicit benchmark opt-in."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness, FactualCorrectness

    if not answer.claims:
        return {}
    response = "\n".join(claim.text for claim in answer.claims)
    async with AsyncOpenAI(api_key=key, base_url="https://api.groq.com/openai/v1",
                           timeout=35, max_retries=0) as client:
        judge = llm_factory(model, provider="openai", client=client)
        result = await Faithfulness(llm=judge).ascore(
            user_input=case["question"], response=response,
            retrieved_contexts=[hit.chunk.text for hit in answer.hits],
        )
        scores = {"ragas_faithfulness": result.value}
        if case["answer"]:
            correctness = await FactualCorrectness(llm=judge).ascore(
                response=response, reference=case["answer"],
            )
            scores["ragas_answer_correctness"] = correctness.value
    return scores
