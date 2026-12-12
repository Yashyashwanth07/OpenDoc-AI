"""Baseline, hybrid and evidence-gated adaptive retrieval."""
from dataclasses import dataclass
from pathlib import PurePosixPath
import re
from time import perf_counter
from typing import Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from config.settings import Settings
from src.generation import ABSTAIN, Claim, Generation, Generator, validate
from src.retrieval import Hit, Index, Reranker, passage, terms

Mode = Literal["baseline", "hybrid", "adaptive"]


@dataclass(frozen=True)
class Plan:
    intent: str
    query: str
    steps: tuple[str, ...] = ()
    follow_up: bool = False


def route(question: str, previous: list[str]) -> Plan:
    lower = question.casefold()
    follow = bool(previous and re.search(
        r"^(and\b|also\b|what about\b|how about\b)|\b(it|its|they|their|those|that one)\b",
        lower,
    ))
    query = f"{previous[-1][:350]}\nFollow-up: {question}" if follow else question
    if re.search(r"\b(compare|contrast|versus|vs\.?|differences?|differ)\b", lower):
        return Plan("Comparison", query, follow_up=follow)
    parts = tuple(p.strip(" ?") for p in re.split(
        r"\s+(?:and|then|also)\s+(?=(?:what|how|when|why|which|who|where|list|explain)\b)|[?;]",
        question, flags=re.I,
    ) if p.strip(" ?"))
    if len(parts) > 1:
        if follow:
            parts = tuple(f"{previous[-1][:350]}\nFollow-up: {p}" for p in parts)
        return Plan("Complex", query, parts[:3], follow)
    if re.match(r"(why\b|explain\b|describe\b|summarize\b|how does\b)", lower):
        return Plan("Conceptual", query, follow_up=follow)
    return Plan("Factual", query, follow_up=follow)


def relevant(hit: Hit) -> bool:
    return hit.similarity >= 0.43 or (
        hit.overlap > 0 and hit.similarity >= 0.25
    ) or hit.overlap >= 0.67


def sufficient(hits: list[Hit], queries: tuple[str, ...], compare: bool) -> bool:
    plausible = [hit for hit in hits if relevant(hit)]
    if not plausible or (compare and len({hit.chunk.document for hit in plausible}) < 2):
        return False
    for query in queries:
        if re.search(r"\be-?mail address\b", query, re.I) and not any(
            re.search(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", hit.chunk.text, re.I)
            for hit in plausible
        ):
            return False
    if len(queries) > 1:
        for query in queries:
            vocabulary = set(terms(query))
            if vocabulary and not any(
                len(vocabulary & set(terms(passage(hit.chunk)))) / len(vocabulary) >= 0.35
                for hit in plausible
            ):
                return False
    return True


class State(TypedDict, total=False):
    plan: Plan
    hits: list[Hit]
    attempt: int
    enough: bool


@dataclass(frozen=True)
class Answer:
    claims: tuple[Claim, ...]
    hits: tuple[Hit, ...]
    strategy: str
    attempts: int
    retrieval_ms: float
    generation_ms: float
    tokens: int | None
    requests: int
    rejected: int

    @property
    def text(self) -> str:
        return "\n\n".join(f"{c.text} [{c.source}]" for c in self.claims) or ABSTAIN


class RAG:
    def __init__(self, index: Index, cfg: Settings, reranker: Reranker | None = None):
        self.index, self.cfg, self.reranker = index, cfg, reranker
        graph = StateGraph(State)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("retry", self._retrieve)
        graph.add_edge(START, "retrieve")
        graph.add_conditional_edges("retrieve", lambda state: END if state["enough"] else "retry")
        graph.add_edge("retry", END)
        self.adaptive = graph.compile()

    def _rank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not self.reranker or not hits:
            return hits
        scores = self.reranker.score(query, [passage(hit.chunk) for hit in hits])
        return [hit for _, hit in sorted(zip(scores, hits), key=lambda pair: -pair[0])]

    def _budget(self, candidates: list[Hit]) -> list[Hit]:
        result, used, ids = [], 0, set()
        for hit in candidates:
            cost = len(hit.chunk.text) + len(hit.chunk.filename) + len(hit.chunk.section) + 80
            if hit.chunk.id not in ids and used + cost <= self.cfg.context_chars:
                result.append(hit)
                ids.add(hit.chunk.id)
                used += cost
                if len(result) == 5:
                    break
        return result

    def _retrieve(self, state: State) -> State:
        plan = state["plan"]
        retry = state.get("attempt", 0) > 0
        depth = 12 if retry else 6
        queries = plan.steps or (plan.query,)
        if plan.intent == "Comparison":
            documents = {chunk.document: chunk.filename for chunk in self.index.chunks}
            query_words = set(terms(plan.query))
            named = [
                doc for doc, filename in documents.items()
                if (words := set(terms(PurePosixPath(filename).stem))) and words <= query_words
            ]
            groups = [
                self._rank(plan.query, self.index.search(plan.query, depth // 2, document=document))
                for document in (named if len(named) >= 2 else documents)
            ]
            groups.sort(key=lambda group: -max(hit.similarity for hit in group))
            # Round-robin also handles documents with fewer chunks.
            ranked = [group[i] for i in range(max(map(len, groups), default=0))
                      for group in groups if i < len(group)]
        else:
            groups = [
                self._rank(q, self.index.search(q, depth, retry or plan.intent != "Conceptual"))
                for q in queries
            ]
            ranked = [group[i] for i in range(max(map(len, groups), default=0))
                      for group in groups if i < len(group)]
        hits = self._budget([hit for hit in ranked if relevant(hit)])
        return {"hits": hits, "attempt": state.get("attempt", 0) + 1,
                "enough": sufficient(hits, queries, plan.intent == "Comparison")}

    def ask(self, question: str, generator: Generator, mode: Mode = "adaptive",
            previous: list[str] | None = None, emit: Callable[[Claim], None] | None = None) -> Answer:
        question = question.strip()
        if not question or len(question) > 1000:
            raise ValueError("Enter a question containing 1 to 1,000 characters.")
        if mode not in {"baseline", "hybrid", "adaptive"}:
            raise ValueError("Unknown RAG mode.")
        start = perf_counter()
        plan = route(question, previous or [])
        if mode == "adaptive":
            with tracing_context(enabled=False):
                result = self.adaptive.invoke({"plan": plan})
            hits, enough, attempts = result["hits"], result["enough"], result["attempt"]
            strategy = plan.intent + (" · conversation rewrite" if plan.follow_up else "")
        else:
            hits = self.index.search(question, 12, hybrid=mode == "hybrid")
            if mode == "hybrid":
                hits = self._rank(question, hits)
            hits, enough, attempts = self._budget(hits), True, 1
            strategy = "Semantic" if mode == "baseline" else "Hybrid"
        retrieval_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        generation = (
            generator.generate(plan.query if mode == "adaptive" else question, hits, emit)
            if enough else Generation(tokens=0)
        )
        claims = tuple(claim for claim in generation.claims if validate(claim, hits))
        rejected = generation.rejected + len(generation.claims) - len(claims)
        if rejected:
            claims = ()
        generation_ms = (perf_counter() - start) * 1000
        return Answer(claims, tuple(hits), strategy, attempts, retrieval_ms, generation_ms,
                      generation.tokens, generation.requests, rejected)

