import hashlib
import io
import json
from types import SimpleNamespace

from docx import Document
import numpy as np
from openpyxl import Workbook
from PIL import Image
import pymupdf
import pytest

from config.settings import Settings
from src.evaluation import metrics
from src.generation import Extractive, ModelGenerator, Quota, ServiceError, groq_generator
from src.ingestion import InputError, ingest
from src.rag import RAG, route
from src.retrieval import Index, terms


class TestEncoder:
    __test__ = False

    def encode(self, inputs):
        matrix = np.zeros((len(inputs), 512), dtype=np.float32)
        for row, element in zip(matrix, inputs):
            for term in terms(element):
                index = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=2).digest()) % 512
                row[index] += 1
        return matrix


def pipeline():
    cfg = Settings()
    chunks = ingest("aurora.txt", b"# Power\nAurora station uses six batteries during outages.", cfg)
    chunks += ingest("boreal.txt", b"# Power\nBoreal station uses two batteries during outages.", cfg)
    return RAG(Index(chunks, TestEncoder()), cfg)


def test_routes():
    assert route("Explain the design", []).intent == "Conceptual"
    assert route("Compare the policies", []).intent == "Comparison"
    assert route("What is the limit and when does it reset?", []).intent == "Complex"
    assert route("And its capacity?", ["What is Aurora?"]).follow_up


@pytest.mark.parametrize("mode", ["baseline", "hybrid", "adaptive"])
def test_end_to_end(mode):
    answer = pipeline().ask("What batteries does Aurora station use?", Extractive(), mode)
    assert answer.claims
    assert "six batteries" in answer.text
    case = {"question": "What batteries?", "answer": "six batteries",
            "evidence": [["aurora.txt", "six batteries"]], "facts": ["six batteries"]}
    assert metrics(answer, case)["citation_accuracy"] == 1


def test_comparison_and_abstention():
    rag = pipeline()
    comparison = rag.ask("Compare Aurora and Boreal station batteries", Extractive())
    assert len({hit.chunk.document for hit in comparison.hits}) == 2
    assert len(comparison.claims) == 2
    missing = rag.ask("Who sculpted Michelangelo's David?", Extractive())
    assert not missing.claims and missing.attempts == 2 and missing.requests == 0


def test_office_pdf_and_csv():
    cfg = Settings()
    docx = Document()
    docx.add_heading("Specifications", 1)
    docx.add_paragraph("The backup generator runs for six hours.")
    stream = io.BytesIO()
    docx.save(stream)
    assert ingest("manual.docx", stream.getvalue(), cfg)[0].section == "Specifications"
    xlsx = Workbook()
    xlsx.active.title = "Stock"
    xlsx.active.append(["Item", "Quantity"])
    xlsx.active.append(["Battery", 4])
    stream = io.BytesIO()
    xlsx.save(stream)
    sheet = ingest("stock.xlsx", stream.getvalue(), cfg)[0]
    assert sheet.section == "Stock" and "Quantity: 4" in sheet.text
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Aurora station has six batteries.")
        assert ingest("manual.pdf", pdf.tobytes(), cfg)[0].page == 1
    assert "Stock: 12" in ingest("A.CSV", b"Item,Stock\nBattery,12", cfg)[0].text


def test_ocr_and_invalid_upload(monkeypatch):
    import src.ingestion

    monkeypatch.setattr(src.ingestion, "ocr", lambda image, cfg: "Scanned page reference")
    for suffix, format in [("png", "PNG"), ("jpg", "JPEG")]:
        stream = io.BytesIO()
        Image.new("RGB", (120, 120), "white").save(stream, format)
        assert ingest(f"scan.{suffix}", stream.getvalue(), Settings())[0].page == 1
    with pytest.raises(InputError):
        ingest("bad.pdf", b"plain text", Settings())
    with pytest.raises(InputError):
        ingest("wrong.docx", b"plain text", Settings())


class FakeModel:
    def __init__(self, *parts):
        self.parts = parts

    def stream(self, messages):
        assert messages[0].type == "system"
        for part in self.parts:
            yield SimpleNamespace(content=part, usage_metadata={"total_tokens": 14})


def test_streamed_claim_and_quota():
    first = '{"claims":[{"text":"The station has six batteries.","source":1,'
    last = '"quote":"uses six batteries"}'
    result = []

    class ObservedModel:
        def stream(self, messages):
            for part in FakeModel(first, last).stream(messages):
                yield part
            assert len(result) == 1
            yield SimpleNamespace(content="]}", usage_metadata={"total_tokens": 14})

    provider = ModelGenerator(ObservedModel(), Quota(1))
    rag = pipeline()
    answer = rag.ask("Aurora station batteries?", provider, "baseline", emit=result.append)
    assert len(result) == 1 and answer.tokens == 14 and answer.requests == 1
    with pytest.raises(ServiceError):
        rag.ask("Aurora station batteries?", provider, "baseline")


def test_unverifiable_claim_is_rejected():
    payload = '{"claims":[{"text":"invented","source":99,"quote":"made-up excerpt"}]}'
    provider = ModelGenerator(FakeModel(payload), Quota(2))
    result = []
    answer = pipeline().ask("Aurora station batteries?", provider, "baseline", emit=result.append)
    assert answer.rejected == 1 and not answer.claims and not result


def test_groq_client_builds_without_requests():
    provider = groq_generator(Settings(), "gsk_mock", Quota(1))
    assert provider.model.model_name == "openai/gpt-oss-20b"


def test_groq_stream_uses_json_and_returns_a_valid_citation():
    import httpx
    from groq import Groq

    def respond(request):
        payload = json.loads(request.content)
        assert payload["model"] == "openai/gpt-oss-20b"
        assert payload["stream"] and payload["response_format"] == {"type": "json_object"}
        assert payload["reasoning_effort"] == "low"
        content = json.dumps({"claims": [
            {"text": "Aurora uses six batteries.", "source": 1, "quote": "uses six batteries"},
        ]})
        delta = {"id": "mock", "created": 1, "model": payload["model"],
                 "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                              "finish_reason": None}]}
        return httpx.Response(200, text=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n",
                              headers={"Content-Type": "text/event-stream"})

    provider = groq_generator(Settings(), "gsk_mock", Quota(1))
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        provider.model.client = Groq(api_key="gsk_mock", http_client=transport).chat.completions
        answer = pipeline().ask("Aurora station batteries?", provider, "baseline")
    assert answer.text == "Aurora uses six batteries. [1]"


def test_provider_rate_limit_is_safe():
    class LimitedModel:
        def stream(self, messages):
            error = RuntimeError("provider diagnostics with private input")
            error.status_code = 429
            raise error

    generator = ModelGenerator(LimitedModel(), Quota(1))
    with pytest.raises(ServiceError, match=r"^Provider quota reached"):
        pipeline().ask("Aurora station batteries?", generator, "baseline")


def test_initial_streamlit_and_chat_flow(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import src.retrieval

    monkeypatch.setattr(src.retrieval.MiniLM, "encode", lambda self, xs: TestEncoder().encode(xs))
    monkeypatch.setenv("OPENDOC_RERANK", "false")
    monkeypatch.setenv("GROQ_API_KEY", "")
    app_path = str(Path(__file__).parents[1] / "app.py")
    page = AppTest.from_file(app_path, default_timeout=45).run()
    assert not page.exception and page.title[0].value == "OpenDoc AI"
    next(button for button in page.button if button.label == "Try sample documents").click().run()
    assert not page.exception
    assert not page.selectbox and not page.text_input and not page.radio
    page.chat_input[0].set_value("What are Aurora station's winter operating hours?").run()
    assert not page.exception
    assert len(page.session_state.history) == 1
    assert "08:00" in page.session_state.history[0]["answer"]
    second = AppTest.from_file(app_path, default_timeout=45).run()
    assert not second.session_state.history and second.session_state.index is None
    assert page.expander[0].label == "Sources"
    next(button for button in page.button if button.label == "Remove").click().run()
    assert not page.exception
    assert not page.session_state.history and len(page.session_state.documents) == 2


def test_uploads_are_prepared_automatically_once(monkeypatch):
    import app

    class Upload(io.BytesIO):
        name = "notes.txt"

    state = SimpleNamespace(get=lambda key, default: getattr(state, key, default))
    processed = []
    monkeypatch.setattr(app.st, "session_state", state)
    monkeypatch.setattr(app, "handle_batch", processed.extend)
    upload = Upload(b"Test document")
    app.sync_uploads([upload, upload])
    app.sync_uploads([upload])
    assert processed == [("notes.txt", b"Test document")]
