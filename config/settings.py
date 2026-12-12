"""Validated application defaults."""
import os
from collections.abc import Mapping

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class Settings(BaseModel):
    upload_mb: int = Field(10, ge=1, le=50)
    max_documents: int = Field(8, ge=1, le=20)
    max_blocks: int = Field(300, ge=1, le=500)
    max_chunks: int = Field(600, ge=1, le=2000)
    context_chars: int = Field(4800, ge=1200, le=8000)
    max_output_tokens: int = Field(1500, ge=256, le=3000)
    requests_per_minute: int = Field(5, ge=1, le=30)
    requests_per_session: int = Field(35, ge=1, le=1000)
    shared_requests_per_minute: int = Field(6, ge=1, le=30)
    timeout: int = Field(30, ge=5, le=90)
    model: str = "openai/gpt-oss-20b"
    ocr_languages: str = "eng"
    local_url: str = ""
    local_model: str = "qwen2.5:1.5b"
    rerank: bool = True
    source_url: str = ""


def settings(secrets: Mapping[str, object] | None = None) -> Settings:
    values = {}
    for name in Settings.model_fields:
        key = f"OPENDOC_{name.upper()}"
        if key in os.environ:
            values[name] = os.environ[key]
        elif secrets and key in secrets:
            values[name] = secrets[key]
    return Settings(**values)
